"""Train and attack every (defense, seed) pair; resumable.

Example (PowerShell):

    $env:PYTHONPATH = ".\\src"
    python -m nids.grid data\\processed\\features experiments\\runs --seeds 0 1 2 3 4 --workers 2

Each job trains ``<defense>_seed<k>`` with ``nids.train`` and then attacks it
with ``nids.run_attacks``; output goes to the run folder, with the console log
in ``job.log``. A job whose ``attacks.json`` already exists is skipped, so the
grid can be stopped and restarted. Every job uses the same thread count and
the pool keeps the same number of jobs running, so all runs are timed under
the same load.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFENSES = ("none", "noise", "adv")


def job(features: Path, runs: Path, defense: str, seed: int, threads: int) -> str:
    name = f"{defense}_seed{seed}"
    out = runs / name
    if (out / "attacks.json").exists():
        return f"{name}: done already"
    out.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    with open(out / "job.log", "w", encoding="utf-8") as log:
        for cmd in (
            [py, "-m", "nids.train", str(features), str(out), "--seed", str(seed),
             "--defense", defense, "--threads", str(threads)],
            [py, "-m", "nids.run_attacks", str(out), str(features), "--threads", str(threads)],
        ):
            log.write("$ " + " ".join(cmd) + "\n")
            log.flush()
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                return f"{name}: FAILED (exit {rc}, see {out / 'job.log'})"
    return f"{name}: ok"


def main() -> None:
    p = argparse.ArgumentParser(description="Defense x seed grid.")
    p.add_argument("features", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--defenses", nargs="+", default=list(DEFENSES), choices=DEFENSES)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    jobs = [(d, s) for s in args.seeds for d in args.defenses]  # seed-major: seed 0 finishes first
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(job, args.features, args.runs, d, s, args.threads) for d, s in jobs]
        for f in futures:
            print(f.result(), flush=True)


if __name__ == "__main__":
    main()
