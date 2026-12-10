"""Cross-check our PGD against the Adversarial Robustness Toolbox (ART).

    python -m nids.art_check data/processed/features experiments/runs experiments/art_check --seed 0

For each of the none / noise / adv models of one seed and each epsilon, runs
ART's ``ProjectedGradientDescentPyTorch`` (L2 norm, targeted at "benign",
100 iterations) on the attack packets the model detects on clean input, and
reports three evasion rates:

* ``art_masked`` -- ART restricted to the five attacker-controlled features
  (ART's ``mask``) and to the feature ranges seen in training (``clip_values``),
  but without our protocol rules (direction of change, byte coupling, 260-byte
  frame limit, whole bytes). Some of these packets could not be sent.
* ``art_projected`` -- the same ART packets passed through our protocol
  projection, so every packet is one an attacker could send.
* ``ours`` -- our own targeted PGD-100 on the same model and packets, read from
  ``experiments/robust_check`` for comparison.

To give ART the same budget units as our attack, the model is wrapped so that it
takes standardized coordinates z = x / std; an L2 ball of radius epsilon in z is
then exactly our standardized L2 budget. Writes ``seed<k>.json``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from art.attacks.evasion import ProjectedGradientDescentPyTorch
from art.estimators.classification import PyTorchClassifier
from torch import nn

from nids.attack import ConstrainedAttack, _predict
from nids.labeling import BENIGN, CLASSES
from nids.model import load

BENIGN_ID = CLASSES.index(BENIGN)
DEFENSES = ("none", "noise", "adv")


class _Scaled(nn.Module):
    """model(z * std): lets ART measure L2 in standardized units."""

    def __init__(self, model: nn.Module, std: np.ndarray):
        super().__init__()
        self.model = model
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.model(z * self.std)


def art_pgd(model: nn.Module, atk: ConstrainedAttack, X: np.ndarray, eps: float, steps: int,
            batch: int) -> np.ndarray:
    """ART targeted L2 PGD on the mutable features, returned in raw feature units."""
    std = atk.std.astype(np.float32)
    lo = (atk.lo / atk.std).astype(np.float32)
    # ART rejects min == max; constant features are outside the mask anyway.
    hi = (atk.hi / atk.std).astype(np.float32)
    hi = np.where(hi > lo, hi, lo + np.maximum(1e-3, np.abs(lo) * 1e-4)).astype(np.float32)
    clf = PyTorchClassifier(model=_Scaled(model.eval(), std), loss=nn.CrossEntropyLoss(),
                            input_shape=(X.shape[1],), nb_classes=len(CLASSES),
                            clip_values=(lo, hi),
                            device_type="cpu")
    pgd = ProjectedGradientDescentPyTorch(clf, norm=2, eps=eps, eps_step=2.5 * eps / steps,
                                          max_iter=steps, targeted=True, batch_size=batch,
                                          verbose=False)
    mask = np.zeros_like(X, dtype=np.float32)
    mask[:, atk.mut_idx] = 1.0
    target = np.zeros((len(X), len(CLASSES)), dtype=np.float32)
    target[:, BENIGN_ID] = 1.0
    z_adv = pgd.generate(x=(X / std).astype(np.float32), y=target, mask=mask)
    return z_adv.astype(np.float64) * atk.std


def run(features: Path, runs: Path, ours_dir: Path, out: Path, seed: int, eps_list: list[float],
        steps: int, batch: int, threads: int) -> dict:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    Xtr = np.load(features / "train.npz", allow_pickle=False)["X"]
    te = np.load(features / "test.npz", allow_pickle=False)
    Xte, yte = te["X"], te["y"]
    is_attack = yte != BENIGN_ID
    ours = json.loads((ours_dir / f"seed{seed}.json").read_text())["white_box_targeted"]

    res: dict = {"seed": seed, "steps": steps, "epsilons": eps_list, "models": {}}
    for d in DEFENSES:
        model = load(runs / f"{d}_seed{seed}" / "model.pt")[0]
        x0 = Xte[is_attack & (_predict(model, Xte) != BENIGN_ID)].astype(np.float64)
        atk = ConstrainedAttack(model, Xtr, BENIGN_ID)
        rows = []
        for eps in eps_list:
            t0 = time.time()
            x_art = art_pgd(model, atk, x0, eps, steps, batch)
            ev_raw = float((_predict(model, x_art.astype(np.float32)) == BENIGN_ID).mean())
            x_feas = atk._finalize(atk._budget_project(atk._project_raw(x_art, x0), x0, eps), x0)
            ev_feas = float((_predict(model, x_feas.astype(np.float32)) == BENIGN_ID).mean())
            our = next((r["evasion_rate"] for r in ours[d] if r["epsilon"] == eps), None)
            row = {"epsilon": eps, "n": int(len(x0)), "art_masked": ev_raw, "art_projected": ev_feas,
                   "ours": our, "l2_art": atk.perturbation(x0, x_art)["l2_mean"],
                   "seconds": round(time.time() - t0, 1)}
            rows.append(row)
            print(f"seed{seed} {d} eps={eps}: ART masked {ev_raw:.4f}  ART+protocol {ev_feas:.4f}  "
                  f"ours {our}  ({row['seconds']}s)", flush=True)
        res["models"][d] = rows

    out.mkdir(parents=True, exist_ok=True)
    (out / f"seed{seed}.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="ART cross-check of targeted PGD for one seed.")
    p.add_argument("features", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ours", type=Path, default=Path("experiments/robust_check"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--eps", type=float, nargs="+", default=[2.0, 4.0])
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    run(a.features, a.runs, a.ours, a.out, a.seed, a.eps, a.steps, a.batch, a.threads)


if __name__ == "__main__":
    main()
