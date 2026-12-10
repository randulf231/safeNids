"""Check that defended models are robust, not just hard to attack with gradients.

    python -m nids.robust_check data/processed/features experiments/runs experiments/robust_check --seed 0

For one seed, loads the none / noise / adv models and runs, at each epsilon:

* white-box targeted PGD (``steps`` steps, pushes toward "benign") against each model;
* transfer: the same attack crafted on the undefended model, replayed on the
  defended ones. If a defence only masks gradients, transfer from an
  undefended model still evades it.

Evasion is measured only on attack packets the target model detects on clean
input. Writes ``seed<k>.json`` into the output folder.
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
DEFENSES = ("none", "noise", "adv")


def run(features: Path, runs: Path, out: Path, seed: int, eps_list: list[float], steps: int,
        threads: int) -> dict:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    Xtr = np.load(features / "train.npz", allow_pickle=False)["X"]
    te = np.load(features / "test.npz", allow_pickle=False)
    Xte, yte = te["X"], te["y"]
    is_attack = yte != BENIGN_ID

    models = {d: load(runs / f"{d}_seed{seed}" / "model.pt")[0] for d in DEFENSES}
    detected = {d: is_attack & (_predict(m, Xte) != BENIGN_ID) for d, m in models.items()}
    attackers = {d: ConstrainedAttack(m, Xtr, BENIGN_ID) for d, m in models.items()}

    res: dict = {"seed": seed, "steps": steps, "epsilons": eps_list, "white_box_targeted": {},
                 "transfer_from_none": {}}
    for eps in eps_list:
        # white-box targeted PGD against each model on its own detected packets
        for d in DEFENSES:
            sel = detected[d]
            adv = attackers[d].pgd(Xte[sel], yte[sel], eps, steps=steps, targeted=True)
            ev = float((_predict(models[d], adv) == BENIGN_ID).mean())
            res["white_box_targeted"].setdefault(d, []).append({"epsilon": eps, "n": int(sel.sum()),
                                                                 "evasion_rate": ev})
            print(f"seed{seed} eps={eps} white-box targeted vs {d}: {ev:.4f}", flush=True)
        # transfer: craft on the undefended model, replay on the defended ones
        src = detected["none"]
        adv_src = attackers["none"].pgd(Xte[src], yte[src], eps, steps=steps, targeted=True)
        for d in ("noise", "adv"):
            keep = detected[d][src]  # packets the target also catches on clean input
            ev = float((_predict(models[d], adv_src[keep]) == BENIGN_ID).mean())
            src_ev = float((_predict(models["none"], adv_src[keep]) == BENIGN_ID).mean())
            res["transfer_from_none"].setdefault(d, []).append(
                {"epsilon": eps, "n": int(keep.sum()), "evasion_rate": ev, "source_evasion_rate": src_ev})
            print(f"seed{seed} eps={eps} transfer none->{d}: {ev:.4f} (on source {src_ev:.4f})", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    (out / f"seed{seed}.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Targeted white-box and transfer checks for one seed.")
    p.add_argument("features", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--eps", type=float, nargs="+", default=[2.0, 4.0])
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    run(a.features, a.runs, a.out, a.seed, a.eps, a.steps, a.threads)


if __name__ == "__main__":
    main()
