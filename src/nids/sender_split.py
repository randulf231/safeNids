"""Split evasion by who sends the packet: the attacker, or the victim device.

    python -m nids.sender_split data/processed/features experiments/runs experiments/sender_split --seed 0

Attack-labelled packets include the victim's replies (external and
compromised-SCADA scenarios: a response from the attacked device; compromised
IED: the HMI's requests are benign, the IED's replies are the attack). An
attacker can only pad, delay or renumber the packets it sends itself, so a
victim reply cannot be changed and keeps its clean prediction.

For the none / noise / adv models of one seed this reruns two attacks on the
detected attack packets -- ART targeted L2 PGD-100 at epsilon 4 (projected) and
the Wasserstein attack at gamma 1 -- and reports evasion over all detected
attack packets, over attacker-sent packets only, and over victim-sent ones.
Writes ``seed<k>.json``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from nids.art_check import art_pgd
from nids.attack import ConstrainedAttack, _predict
from nids.features import FEATURES
from nids.labeling import BENIGN, CLASSES
from nids.model import load

BENIGN_ID = CLASSES.index(BENIGN)
DEFENSES = ("none", "noise", "adv")
IDX = {n: i for i, n in enumerate(FEATURES)}


def attacker_sent(X: np.ndarray, scenario: np.ndarray) -> np.ndarray:
    """True where the attacker sends the packet (requests, except in the compromised-IED scenario)."""
    req = X[:, IDX["is_request"]] == 1
    return np.where(scenario == "compromised-ied", ~req, req)


def run(features: Path, runs: Path, out: Path, seed: int, eps: float, gamma: float, threads: int) -> dict:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    Xtr = np.load(features / "train.npz", allow_pickle=False)["X"]
    te = np.load(features / "test.npz", allow_pickle=False)
    Xte, yte, scen = te["X"], te["y"], te["scenario"]
    res: dict = {"seed": seed, "epsilon": eps, "gamma": gamma, "models": {}}
    for d in DEFENSES:
        model = load(runs / f"{d}_seed{seed}" / "model.pt")[0]
        det = (yte != BENIGN_ID) & (_predict(model, Xte) != BENIGN_ID)
        x0 = Xte[det].astype(np.float64)
        own = attacker_sent(x0, scen[det])
        atk = ConstrainedAttack(model, Xtr, BENIGN_ID)
        art = atk._finalize(atk._budget_project(atk._project_raw(art_pgd(model, atk, x0, eps, 100, 4096), x0),
                                                x0, eps), x0)
        wass = atk.wasserstein(x0, gamma)
        row = {"n": int(len(x0)), "n_attacker_sent": int(own.sum())}
        for name, xa in (("art_pgd", art), ("wasserstein", wass)):
            ev = _predict(model, xa.astype(np.float32)) == BENIGN_ID
            row[name] = {"all": float(ev.mean()), "attacker_sent": float(ev[own].mean()),
                         "victim_sent": float(ev[~own].mean())}
        res["models"][d] = row
        print(f"seed{seed} {d}: {json.dumps(row)}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"seed{seed}.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Evasion split by packet sender for one seed.")
    p.add_argument("features", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--eps", type=float, default=4.0)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    run(a.features, a.runs, a.out, a.seed, a.eps, a.gamma, a.threads)


if __name__ == "__main__":
    main()
