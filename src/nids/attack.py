"""Protocol-constrained adversarial attacks against the Modbus MLP detector.

A NIDS adversary does not perturb pixels; it crafts packets that still work as
attacks and still parse as Modbus/TCP. So a gradient step is not enough: the
result must stay on the manifold of packets the attacker could actually send.
We therefore restrict FGSM and PGD to the few features a compromised host can
change without breaking the attack, following the problem-space view of Galli
et al. (ITASEC 2026) and Apruzzese et al. (2022):

* **Padding** -- append junk bytes to the PDU. This can only *raise*
  ``payload_len``, and ``ip_len`` and ``mb_len`` move with it byte for byte. The
  frame may not exceed the 260-byte Modbus/TCP limit.
* **Jitter** -- delay the packet. This can only *raise* ``log_dt_prev`` and
  ``log_resp_latency`` and can only *lower* ``log_rate_1s`` (slower traffic),
  each bounded by what benign traffic shows.
* **Transaction ID** -- the attacker sets it freely, so ``log_tid_jump`` may
  move either way within its benign range.

Every other feature -- the function code, register address and quantity, unit
ID, TCP flags, the request/response role -- carries the attack's meaning or the
connection's identity and is held fixed. Perturbations are made and measured in
standardized feature space (the units the model sees); padding and timing
couplings are enforced in raw bytes/seconds after each step.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from nids.features import FEATURES

# Modbus/TCP: 7-byte MBAP header + up to 253-byte PDU = 260 bytes on the wire.
MAX_ADU = 260
# ip_len = payload_len + 52 (20-byte IPv4 + 32-byte TCP with options), seen in the data.
IP_OVERHEAD = 52

_IDX = {name: i for i, name in enumerate(FEATURES)}


def mutable_spec() -> dict[str, int]:
    """Attacker-controllable features and the allowed direction of change.

    +1: may only increase, -1: may only decrease, 0: may move either way.
    """
    return {
        "payload_len": +1,       # padding adds bytes
        "log_dt_prev": +1,       # jitter only delays
        "log_resp_latency": +1,  # jitter only delays
        "log_rate_1s": -1,       # slower traffic, never faster
        "log_tid_jump": 0,       # attacker chooses the transaction ID
    }
    # ip_len and mb_len are not listed: they are driven by payload_len below.


def _feature_bounds(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Raw per-feature [min, max] over a reference set (benign+attack traffic)."""
    return X.min(0), X.max(0)


class ConstrainedAttack:
    """FGSM / PGD limited to protocol-valid, attacker-controllable moves.

    Budgets (``epsilon``) are in standardized units: a feature's raw change
    divided by its training std, so one unit is one standard deviation and the
    budget is comparable across features.
    """

    def __init__(self, model: nn.Module, X_ref: np.ndarray, benign_id: int):
        self.model = model.eval()
        self.benign_id = int(benign_id)
        std = model.net[0].std.detach().cpu().numpy().astype(np.float64)
        self.std = np.where(std > 0, std, 1.0)
        self.lo, self.hi = _feature_bounds(X_ref.astype(np.float64))
        spec = mutable_spec()
        self.mut_idx = np.array([_IDX[n] for n in spec], dtype=np.int64)
        self.direction = np.array([spec[n] for n in spec], dtype=np.float64)
        self.i_pay, self.i_ip, self.i_mb = _IDX["payload_len"], _IDX["ip_len"], _IDX["mb_len"]

    # -- raw-space projection ------------------------------------------------
    def _project_raw(self, x_adv: np.ndarray, x0: np.ndarray) -> np.ndarray:
        """Enforce direction, per-feature bounds and the byte couplings in raw space."""
        out = x0.copy()
        for col, d in zip(self.mut_idx, self.direction):
            v = x_adv[:, col]
            if d > 0:
                v = np.maximum(v, x0[:, col])
            elif d < 0:
                v = np.minimum(v, x0[:, col])
            out[:, col] = np.clip(v, self.lo[col], self.hi[col])
        # Padding moves ip_len and mb_len with payload_len. payload_len is the TCP
        # payload, i.e. the Modbus ADU, capped at 260 bytes. Bytes stay continuous
        # here so the budget projection is exact; _finalize rounds them at the end.
        return self._couple_padding(out, x0, round_bytes=False)

    def _couple_padding(self, out: np.ndarray, x0: np.ndarray, round_bytes: bool) -> np.ndarray:
        pay0 = x0[:, self.i_pay]
        max_extra = np.maximum(MAX_ADU - pay0, 0.0)
        extra = np.clip(out[:, self.i_pay] - pay0, 0.0, max_extra)
        if round_bytes:
            extra = np.minimum(np.round(extra), max_extra)
        out[:, self.i_pay] = pay0 + extra
        out[:, self.i_ip] = x0[:, self.i_ip] + extra
        out[:, self.i_mb] = x0[:, self.i_mb] + extra
        return out

    def _finalize(self, x_adv: np.ndarray, x0: np.ndarray) -> np.ndarray:
        """Round padding to whole bytes as the last step (an attacker sends whole bytes)."""
        return self._couple_padding(x_adv.copy(), x0, round_bytes=True)

    def _to_std(self, x: np.ndarray) -> np.ndarray:
        return x / self.std

    def _budget_project(self, x_adv: np.ndarray, x0: np.ndarray, eps: float) -> np.ndarray:
        """Clip the standardized L2 norm of the perturbation to ``eps``."""
        delta = self._to_std(x_adv) - self._to_std(x0)
        norm = np.linalg.norm(delta, axis=1, keepdims=True)
        factor = np.minimum(1.0, eps / np.maximum(norm, 1e-12))
        return (self._to_std(x0) + delta * factor) * self.std

    # -- gradient ------------------------------------------------------------
    def _grad(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        t = torch.tensor(x, dtype=torch.float32, requires_grad=True)
        logits = self.model(t)
        loss = nn.functional.cross_entropy(logits, torch.tensor(y, dtype=torch.long))
        loss.backward()
        return t.grad.detach().cpu().numpy().astype(np.float64)

    def _benign_margin(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Benign margin z_benign - max_{j != benign} z_j and its raw-space gradient.

        Unlike cross-entropy, the margin does not saturate on confidently detected
        packets, so its gradient still points somewhere useful."""
        t = torch.tensor(x, dtype=torch.float32, requires_grad=True)
        z = self.model(t)
        other = z.clone()
        other[:, self.benign_id] = -torch.inf
        margin = z[:, self.benign_id] - other.max(1).values
        margin.sum().backward()
        return (margin.detach().cpu().numpy().astype(np.float64),
                t.grad.detach().cpu().numpy().astype(np.float64))

    def _mask(self, g: np.ndarray) -> np.ndarray:
        m = np.zeros_like(g)
        m[:, self.mut_idx] = g[:, self.mut_idx]
        return m

    # -- public API ----------------------------------------------------------
    def fgsm(self, X: np.ndarray, y: np.ndarray, eps: float) -> np.ndarray:
        x0 = X.astype(np.float64)
        # Ascend the loss on the true label, in standardized space, mutable dims only.
        g = self._mask(self._grad(x0, y) * self.std)  # chain through standardization
        step = np.sign(g) * eps * self.std
        x_adv = self._budget_project(self._project_raw(x0 + step, x0), x0, eps)
        return self._finalize(x_adv, x0).astype(np.float32)

    def pgd(self, X: np.ndarray, y: np.ndarray, eps: float, steps: int = 20,
            alpha: float | None = None, targeted: bool = False) -> np.ndarray:
        """Untargeted: raise the loss of the true label. Targeted: lower the loss of
        the benign label, i.e. push straight toward "benign" (the evasion goal)."""
        x0 = X.astype(np.float64)
        alpha = alpha if alpha is not None else 2.5 * eps / steps
        x_adv = x0.copy()
        benign = np.full(len(x0), self.benign_id)
        for _ in range(steps):
            g = -self._grad(x_adv, benign) if targeted else self._grad(x_adv, y)
            g = self._mask(g * self.std)
            x_adv = x_adv + np.sign(g) * alpha * self.std
            x_adv = self._project_raw(x_adv, x0)
            x_adv = self._budget_project(x_adv, x0, eps)
        return self._finalize(x_adv, x0).astype(np.float32)

    def transport_cost(self, X: np.ndarray, X_adv: np.ndarray) -> np.ndarray:
        """Per-packet transport cost c(x, x') = squared standardized L2 distance."""
        d = self._to_std(X_adv.astype(np.float64)) - self._to_std(X.astype(np.float64))
        return (d ** 2).sum(1)

    def wasserstein(self, X: np.ndarray, gamma: float, steps: int = 200, lr: float = 0.1,
                    kappa: float = 1.0) -> np.ndarray:
        """Wasserstein distributional attack (Sinha et al., ICLR 2018), protocol-constrained.

        Instead of giving every packet the same L2 ball, the attacker moves the
        whole distribution of its packets and pays a transport cost
        c(x, x') = ||x' - x||^2 in standardized units. Each packet solves the
        Lagrangian relaxation

            max_x'  min(m(x'), kappa) - gamma * c(x, x'),

        where m is the benign logit margin z_benign - max_{j != benign} z_j (the
        evasion goal). Packets that are cheap to hide move far, expensive ones
        stay. The Wasserstein-2 distance between the clean and adversarial packet
        distributions is at most sqrt(mean c), reported as the budget; a large
        ``gamma`` means a small budget. ``kappa`` caps the margin so a packet stops
        once it is classified benign with that margin and the penalty then pulls it
        back toward the cheapest evading point.

        The ascent uses Adam steps of size ``lr`` (standardized units). After every
        step the same raw-space projection as PGD applies: mutable features only,
        allowed directions, value ranges seen in training, byte coupling and the
        260-byte frame limit. For each packet the cheapest evading iterate is kept
        (the last iterate if it never evades), with padding rounded to whole bytes.
        """
        x0 = X.astype(np.float64)
        n = len(x0)
        w = 1.0 / self.std ** 2
        # One raw byte of padding moves payload_len, ip_len and mb_len together.
        w_pay = w[self.i_pay] + w[self.i_ip] + w[self.i_mb]
        b1, b2, tiny = 0.9, 0.999, 1e-8
        m1 = np.zeros_like(x0)
        m2 = np.zeros_like(x0)
        x_adv = x0.copy()
        best = x0.copy()
        best_cost = np.full(n, np.inf)
        for t in range(1, steps + 1):
            margin, g = self._benign_margin(x_adv)
            g[margin >= kappa] = 0.0          # capped margin: no reward past kappa
            cost_g = 2.0 * (x_adv - x0) * w
            cost_g[:, self.i_pay] = 2.0 * (x_adv[:, self.i_pay] - x0[:, self.i_pay]) * w_pay
            g_std = self._mask((g - gamma * cost_g) * self.std)  # gradient in standardized units
            m1 = b1 * m1 + (1 - b1) * g_std
            m2 = b2 * m2 + (1 - b2) * g_std ** 2
            step = lr * (m1 / (1 - b1 ** t)) / (np.sqrt(m2 / (1 - b2 ** t)) + tiny)
            x_adv = self._project_raw(x_adv + step * self.std, x0)
            # keep the cheapest whole-byte packet that already evades
            cand = self._finalize(x_adv, x0)
            ev = _predict(self.model, cand.astype(np.float32)) == self.benign_id
            cost = self.transport_cost(x0, cand)
            better = ev & (cost < best_cost)
            best[better] = cand[better]
            best_cost[better] = cost[better]
        never = ~np.isfinite(best_cost)
        best[never] = self._finalize(x_adv, x0)[never]
        return best.astype(np.float32)

    def noise(self, X: np.ndarray, sigma: float, eps: float, rng: np.random.Generator) -> np.ndarray:
        """Random Gaussian move of the mutable features (noise-injection baseline).

        Same feasible region as the attacks -- mutable features only, allowed
        directions, 260-byte limit, L2 budget ``eps`` -- but a random direction
        instead of the worst one. ``sigma`` is in standardized units.
        """
        x0 = X.astype(np.float64)
        z = np.zeros_like(x0)
        z[:, self.mut_idx] = rng.normal(0.0, sigma, size=(len(x0), len(self.mut_idx)))
        x_adv = self._budget_project(self._project_raw(x0 + z * self.std, x0), x0, eps)
        return self._finalize(x_adv, x0).astype(np.float32)

    # -- measurement ---------------------------------------------------------
    def perturbation(self, X: np.ndarray, X_adv: np.ndarray) -> dict:
        delta_std = self._to_std(X_adv.astype(np.float64)) - self._to_std(X.astype(np.float64))
        l2 = np.linalg.norm(delta_std, axis=1)
        l0 = (np.abs(delta_std) > 1e-6).sum(1)
        return {"l2_mean": float(l2.mean()), "l2_max": float(l2.max()),
                "l0_mean": float(l0.mean()), "linf_mean": float(np.abs(delta_std).max(1).mean())}


@torch.no_grad()
def _predict(model: nn.Module, X: np.ndarray, batch: int = 65536) -> np.ndarray:
    model.eval()
    out = [model(torch.from_numpy(X[i:i + batch].astype(np.float32))).argmax(1).numpy()
           for i in range(0, len(X), batch)]
    return np.concatenate(out) if out else np.empty(0, dtype=np.int64)


def evasion_rate(model: nn.Module, X_adv: np.ndarray, y: np.ndarray, benign_id: int,
                 originally_detected: np.ndarray) -> float:
    """Fraction of attacks caught on clean input that now slip through as benign."""
    pred = _predict(model, X_adv)
    evaded = originally_detected & (pred == benign_id)
    return float(evaded.sum() / max(originally_detected.sum(), 1))
