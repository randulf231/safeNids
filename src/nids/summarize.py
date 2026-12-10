"""Pool the defense x seed grid into mean +/- std per defense.

Example (PowerShell):

    $env:PYTHONPATH = ".\\src"
    python -m nids.summarize data\\processed\\features experiments\\runs experiments\\defense_summary.json

Reads ``metrics.json`` and ``attacks.json`` of every ``<defense>_seed<k>`` run.
Latency and throughput are re-measured here, one model at a time on an idle
machine, because the grid trains two jobs at once and timings taken there
would include that load. Robust detection under attack keeps the false
positives of the clean model (the adversary only alters its own attack
packets) and loses the true positives the attack turns into misses.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from nids.labeling import BENIGN, CLASSES
from nids.model import load

RUN_RE = re.compile(r"^(none|noise|adv)_seed(\d+)$")


def stats(values: list[float]) -> dict:
    a = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(a):
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "n": int(len(a))}


def robust_detection(det: dict, n_attacks: int, n_benign: int, evasion: float) -> dict:
    """Detection precision/recall/F1 once the adversary hides ``evasion`` of the caught attacks."""
    tp = det["recall"] * n_attacks
    fp = det["false_positive_rate"] * n_benign
    tp_adv = tp * (1.0 - evasion)
    p = tp_adv / (tp_adv + fp) if tp_adv + fp else 0.0
    r = tp_adv / n_attacks if n_attacks else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1}


@torch.no_grad()
def benchmark(model_path: Path, X: np.ndarray, threads: int) -> dict:
    torch.set_num_threads(threads)
    model, _ = load(model_path)
    one = torch.from_numpy(X[:1])
    for _ in range(50):
        model(one)
    t = time.perf_counter()
    for _ in range(1000):
        model(one)
    latency_ms = (time.perf_counter() - t) / 1000 * 1000
    big = torch.from_numpy(X[:65536])
    model(big)
    best = float("inf")
    for _ in range(5):
        t = time.perf_counter()
        model(big)
        best = min(best, time.perf_counter() - t)
    return {"latency_ms": latency_ms, "throughput_kpps": len(big) / best / 1000}


def summarize(features: Path, runs: Path, threads: int) -> dict:
    te = np.load(features / "test.npz", allow_pickle=False)
    X, y = te["X"], te["y"]
    benign = CLASSES.index(BENIGN)
    n_attacks, n_benign = int((y != benign).sum()), int((y == benign).sum())

    per_def: dict[str, list[dict]] = {}
    for d in sorted(runs.iterdir()):
        m = RUN_RE.match(d.name)
        if not m or not (d / "attacks.json").exists():
            continue
        met = json.loads((d / "metrics.json").read_text())
        atk = json.loads((d / "attacks.json").read_text())
        bench = benchmark(d / "model.pt", X, threads)
        best_epoch = met["cost"]["best_epoch"]
        hist = {h["epoch"]: h for h in met["history"]}
        per_def.setdefault(m.group(1), []).append({
            "run": d.name, "seed": int(m.group(2)), "metrics": met, "attacks": atk, "bench": bench,
            "time_to_best_s": hist.get(best_epoch, {}).get("elapsed_s"),
        })
        print(f"{d.name}: F1 {met['test']['detection']['f1']:.4f}, "
              f"PGD eps4 evasion {atk['attacks']['pgd'][-1]['evasion_rate']:.3f}", flush=True)

    out: dict = {"test_attacks": n_attacks, "test_benign": n_benign, "defenses": {}}
    for name, rs in per_def.items():
        eps = rs[0]["attacks"]["epsilons"]
        t = [r["metrics"]["test"] for r in rs]
        c = [r["metrics"]["cost"] for r in rs]
        entry = {
            "runs": [r["run"] for r in rs],
            "config": rs[0]["metrics"].get("defense", {"name": "none"}),
            "clean": {
                "detection_f1": stats([x["detection"]["f1"] for x in t]),
                "detection_recall": stats([x["detection"]["recall"] for x in t]),
                "detection_precision": stats([x["detection"]["precision"] for x in t]),
                "false_positive_rate": stats([x["detection"]["false_positive_rate"] for x in t]),
                "macro_f1": stats([x["macro_f1"] for x in t]),
                "accuracy": stats([x["accuracy"] for x in t]),
            },
            "attack": {},
            "per_family_pgd_max_eps": {},
            "cost": {
                "params": c[0]["params"],
                "model_kb": c[0]["model_kb"],
                "latency_ms": stats([r["bench"]["latency_ms"] for r in rs]),
                "throughput_kpps": stats([r["bench"]["throughput_kpps"] for r in rs]),
                "train_seconds": stats([x["train_seconds"] for x in c]),
                "peak_train_mb": stats([x.get("peak_train_mb") for x in c]),
                "best_epoch": stats([x["best_epoch"] for x in c]),
                "time_to_best_s": stats([r["time_to_best_s"] for r in rs]),
            },
        }
        for kind in ("fgsm", "pgd"):
            rows = []
            for i, e in enumerate(eps):
                ev = [r["attacks"]["attacks"][kind][i]["evasion_rate"] for r in rs]
                rob = [robust_detection(r["metrics"]["test"]["detection"], n_attacks, n_benign, v)
                       for r, v in zip(rs, ev)]
                rows.append({
                    "epsilon": e,
                    "evasion_rate": stats(ev),
                    "robust_recall": stats([x["recall"] for x in rob]),
                    "robust_f1": stats([x["f1"] for x in rob]),
                    "l2_mean": stats([r["attacks"]["attacks"][kind][i]["budget"]["l2_mean"] for r in rs]),
                    "l0_mean": stats([r["attacks"]["attacks"][kind][i]["budget"]["l0_mean"] for r in rs]),
                })
            entry["attack"][kind] = rows
        fams = rs[0]["attacks"]["attacks"]["pgd"][-1]["per_family"]
        for fam in fams:
            vals = [r["attacks"]["attacks"]["pgd"][-1]["per_family"].get(fam, {}).get("evasion_rate") for r in rs]
            entry["per_family_pgd_max_eps"][fam] = {"n": fams[fam]["n"], "evasion_rate": stats(vals)}
        out["defenses"][name] = entry
    out["epsilons"] = eps if per_def else []
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Pool defense runs into mean +/- std.")
    p.add_argument("features", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    s = summarize(args.features, args.runs, args.threads)
    args.out.write_text(json.dumps(s, indent=2))
    for name, e in s["defenses"].items():
        f1 = e["clean"]["detection_f1"]
        ev = e["attack"]["pgd"][-1]["evasion_rate"]
        print(f"{name:6s} n={f1['n']}  clean F1 {f1['mean']:.4f}±{f1['std']:.4f}  "
              f"PGD eps{s['epsilons'][-1]} evasion {ev['mean']:.3f}±{ev['std']:.3f}")


if __name__ == "__main__":
    main()
