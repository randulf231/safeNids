"""Why are some undefended seeds far easier to evade than others?

    python -m nids.seed_analysis data/processed/features experiments/runs experiments/seed_analysis.json

For each undefended model (seeds 0-4) it measures, on the attack packets the
model detects:

* per-attack-family evasion under ART targeted L2 PGD-100 (epsilon 4, projected
  onto the protocol constraints), to see which families drive the spread;
* reliance on attacker-controlled features: the share of the input-gradient
  norm of the benign margin (in standardized units) that falls on the five
  mutable features. A model whose decision leans on features the attacker can
  move should be easier to evade;
* the clean benign margin z_benign - max_{j != benign} z_j (how far packets
  start from the decision boundary).

It also reports the Spearman correlation across seeds between each measure and
the evasion rate. Writes one JSON file.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from nids.art_check import art_pgd
from nids.attack import ConstrainedAttack, _predict
from nids.labeling import BENIGN, CLASSES
from nids.model import load

BENIGN_ID = CLASSES.index(BENIGN)


def run(features: Path, runs: Path, out: Path, eps: float, seeds: list[int]) -> dict:
    torch.set_num_threads(4)
    Xtr = np.load(features / "train.npz", allow_pickle=False)["X"]
    te = np.load(features / "test.npz", allow_pickle=False)
    Xte, yte = te["X"], te["y"]
    rows = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = load(runs / f"none_seed{seed}" / "model.pt")[0]
        det = (yte != BENIGN_ID) & (_predict(model, Xte) != BENIGN_ID)
        x0, y0 = Xte[det].astype(np.float64), yte[det]
        atk = ConstrainedAttack(model, Xtr, BENIGN_ID)
        xa = atk._finalize(atk._budget_project(atk._project_raw(art_pgd(model, atk, x0, eps, 100, 4096), x0),
                                               x0, eps), x0)
        ev = _predict(model, xa.astype(np.float32)) == BENIGN_ID
        margin, g = atk._benign_margin(x0)
        g_std = np.abs(g * atk.std)  # gradient in standardized units
        share = (g_std[:, atk.mut_idx] ** 2).sum(1) / np.maximum((g_std ** 2).sum(1), 1e-30)
        fam = {CLASSES[c]: {"n": int((y0 == c).sum()), "evasion": float(ev[y0 == c].mean())}
               for c in np.unique(y0)}
        row = {"seed": seed, "evasion": float(ev.mean()), "mutable_grad_share": float(np.median(share)),
               "clean_margin_median": float(np.median(margin)), "per_family": fam}
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "per_family"}),
              {k: round(v["evasion"], 3) for k, v in fam.items()}, flush=True)
    ev = [r["evasion"] for r in rows]
    corr = {m: float(spearmanr([r[m] for r in rows], ev).statistic)
            for m in ("mutable_grad_share", "clean_margin_median")}
    res = {"epsilon": eps, "seeds": rows, "spearman_vs_evasion": corr}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print("spearman", corr)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Explain seed-to-seed spread in robustness.")
    p.add_argument("features", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--eps", type=float, default=4.0)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = p.parse_args()
    run(a.features, a.runs, a.out, a.eps, a.seeds)


if __name__ == "__main__":
    main()
