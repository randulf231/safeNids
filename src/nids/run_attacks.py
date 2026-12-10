"""Run constrained FGSM and PGD against a trained detector over a budget sweep.

Example (PowerShell):

    $env:PYTHONPATH = ".\\src"
    python -m nids.run_attacks experiments\\runs\\mlp_seed0 data\\processed\\features

Writes ``attacks.json`` into the run folder: clean detection, then evasion rate
and perturbation budget (L0/L2/Linf, standardized) for each attack and epsilon,
overall and per attack family. Attacks are measured only on test-set packets
that the clean model actually detects, so the evasion rate is the fraction of
genuine catches an adversary can turn into misses.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from nids.attack import ConstrainedAttack, _predict
from nids.labeling import BENIGN, CLASSES
from nids.model import load

BENIGN_ID = CLASSES.index(BENIGN)
DEFAULT_EPS = [0.25, 0.5, 1.0, 2.0, 4.0]


def run(run_dir: Path, features: Path, eps_list: list[float], pgd_steps: int, seed: int,
        threads: int = 4) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)
    model, _ = load(run_dir / "model.pt")

    tr = np.load(features / "train.npz", allow_pickle=False)
    te = np.load(features / "test.npz", allow_pickle=False)
    Xtr, Xte, yte = tr["X"], te["X"], te["y"]

    # Attacks perturb attack packets only; the reference range comes from training.
    atk = ConstrainedAttack(model, Xtr, BENIGN_ID)
    clean_pred = _predict(model, Xte)
    is_attack = yte != BENIGN_ID
    detected = is_attack & (clean_pred != BENIGN_ID)

    families = [c for c in CLASSES if c != BENIGN]
    out: dict = {
        "run": run_dir.name,
        "pgd_steps": pgd_steps,
        "seed": seed,
        "test_attacks": int(is_attack.sum()),
        "clean_detected": int(detected.sum()),
        "clean_detection_recall": float(detected.sum() / max(is_attack.sum(), 1)),
        "epsilons": eps_list,
        "attacks": {},
    }

    Xatk, yatk = Xte[detected], yte[detected]  # only packets we actually catch
    fam_of = yatk

    for name, fn in [("fgsm", lambda e: atk.fgsm(Xatk, yatk, e)),
                     ("pgd", lambda e: atk.pgd(Xatk, yatk, e, steps=pgd_steps))]:
        rows = []
        for eps in eps_list:
            X_adv = fn(eps)
            pred = _predict(model, X_adv)
            evaded = pred == BENIGN_ID
            budget = atk.perturbation(Xatk, X_adv)
            per_family = {}
            for fi, fam in enumerate(families):
                sel = fam_of == CLASSES.index(fam)
                if sel.any():
                    per_family[fam] = {"n": int(sel.sum()),
                                       "evasion_rate": float(evaded[sel].mean())}
            rows.append({"epsilon": eps,
                         "evasion_rate": float(evaded.mean()),
                         "budget": budget,
                         "per_family": per_family})
            print(f"{name} eps={eps}: evasion={evaded.mean():.3f} "
                  f"L2={budget['l2_mean']:.2f} L0={budget['l0_mean']:.1f}", flush=True)
        out["attacks"][name] = rows

    (run_dir / "attacks.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Constrained adversarial attack sweep.")
    p.add_argument("run_dir", type=Path, help="Run folder with model.pt")
    p.add_argument("features", type=Path, help="Folder with test.npz / train.npz")
    p.add_argument("--eps", type=float, nargs="+", default=DEFAULT_EPS)
    p.add_argument("--pgd-steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    out = run(args.run_dir, args.features, args.eps, args.pgd_steps, args.seed, args.threads)
    print(json.dumps({"clean_recall": out["clean_detection_recall"],
                      "pgd_eps4_evasion": out["attacks"]["pgd"][-1]["evasion_rate"]}, indent=1))


if __name__ == "__main__":
    main()
