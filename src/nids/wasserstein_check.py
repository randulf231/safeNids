"""Protocol-constrained Wasserstein attack against the none / noise / adv models of one seed.

    python -m nids.wasserstein_check data/processed/features experiments/runs experiments/wasserstein --seed 0

For every penalty ``gamma`` the attack (``ConstrainedAttack.wasserstein``) is run
white-box against each model, on the attack packets that model detects on clean
input. Per gamma it records the evasion rate and the transport budget: the
Wasserstein-2 bound sqrt(mean c) over all attacked packets, plus the mean L2
and L0 of the perturbation. Because the attack is non-convex, a smaller gamma
does not always find more evasions, so it also records "best of gammas": an
attacker who runs every gamma and, per packet, sends the cheapest version that
evades. Writes ``seed<k>.json`` into the output folder.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from nids.attack import ConstrainedAttack, _predict
from nids.labeling import BENIGN, CLASSES
from nids.model import load

BENIGN_ID = CLASSES.index(BENIGN)
DEFENSES = ("none", "noise", "adv")


def _summary(atk: ConstrainedAttack, x: np.ndarray, adv: np.ndarray, evaded: np.ndarray) -> dict:
    cost = atk.transport_cost(x, adv)
    p = atk.perturbation(x, adv)
    return {"evasion_rate": float(evaded.mean()), "w2_bound": float(np.sqrt(cost.mean())),
            "l2_mean": p["l2_mean"], "l2_max": p["l2_max"], "l0_mean": p["l0_mean"]}


def run(features: Path, runs: Path, out: Path, seed: int, gammas: list[float], steps: int,
        lr: float, threads: int) -> dict:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    Xtr = np.load(features / "train.npz", allow_pickle=False)["X"]
    te = np.load(features / "test.npz", allow_pickle=False)
    Xte, yte = te["X"], te["y"]
    is_attack = yte != BENIGN_ID

    res: dict = {"seed": seed, "steps": steps, "lr": lr, "gammas": gammas, "models": {}}
    for d in DEFENSES:
        model = load(runs / f"{d}_seed{seed}" / "model.pt")[0]
        sel = is_attack & (_predict(model, Xte) != BENIGN_ID)
        x = Xte[sel]
        atk = ConstrainedAttack(model, Xtr, BENIGN_ID)
        rows = []
        best = x.copy()
        best_cost = np.full(len(x), np.inf)
        for g in gammas:
            t0 = time.time()
            adv = atk.wasserstein(x, g, steps=steps, lr=lr)
            evaded = _predict(model, adv) == BENIGN_ID
            row = {"gamma": g, "n": int(len(x)), **_summary(atk, x, adv, evaded),
                   "seconds": round(time.time() - t0, 1)}
            rows.append(row)
            cost = atk.transport_cost(x, adv)
            better = evaded & (cost < best_cost)
            best[better] = adv[better]
            best_cost[better] = cost[better]
            print(f"seed{seed} {d} gamma={g}: evasion {row['evasion_rate']:.4f} "
                  f"W2<={row['w2_bound']:.3f} L2={row['l2_mean']:.3f} ({row['seconds']}s)", flush=True)
        evaded_any = np.isfinite(best_cost)
        best_of = {"n": int(len(x)), **_summary(atk, x, best, evaded_any)}
        print(f"seed{seed} {d} best of gammas: evasion {best_of['evasion_rate']:.4f} "
              f"W2<={best_of['w2_bound']:.3f}", flush=True)
        res["models"][d] = {"per_gamma": rows, "best_of_gammas": best_of}

    out.mkdir(parents=True, exist_ok=True)
    (out / f"seed{seed}.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Wasserstein attack sweep for one seed.")
    p.add_argument("features", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--gammas", type=float, nargs="+", default=[3.0, 1.0, 0.3, 0.1])
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    run(a.features, a.runs, a.out, a.seed, a.gammas, a.steps, a.lr, a.threads)


if __name__ == "__main__":
    main()
