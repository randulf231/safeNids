"""Train and evaluate the MLP detector on the time-split feature files.

Example (PowerShell):

    $env:PYTHONPATH = ".\\src"
    python -m nids.train data\\processed\\features experiments\\runs\\mlp_seed0 --seed 0
    python -m nids.train data\\processed\\features experiments\\runs\\adv_seed0 --seed 0 --defense adv

Writes ``model.pt`` and ``metrics.json`` (accuracy, macro-F1, attack-vs-benign
detection, per-class report, confusion matrix, latency, throughput, size,
peak memory and convergence) into the run folder.

Defenses (``--defense``) add, to every batch, one extra copy of each attack
packet moved inside the attacker's feasible region (the five mutable features,
their allowed directions, the 260-byte limit and an L2 budget ``--defense-eps``):

* ``none``  -- no extra copies (baseline).
* ``noise`` -- a random Gaussian move (noise injection, ``--noise-sigma``).
* ``adv``   -- the worst-case move found by constrained PGD (adversarial training).

Both defenses see the same features and budget, so any difference between them
comes from worst-case versus random perturbations.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch import nn

from nids.attack import ConstrainedAttack
from nids.labeling import BENIGN, CLASSES
from nids.model import MLPDetector, save

BENIGN_ID = CLASSES.index(BENIGN)


def load_split(folder: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(folder / f"{name}.npz", allow_pickle=False)
    return d["X"], d["y"]


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, batch: int = 65536) -> np.ndarray:
    model.eval()
    out = [model(torch.from_numpy(X[i:i + batch])).argmax(1).numpy() for i in range(0, len(X), batch)]
    return np.concatenate(out) if out else np.empty(0, dtype=np.int64)


def evaluate(y: np.ndarray, pred: np.ndarray) -> dict:
    present = sorted(set(y.tolist()) | set(pred.tolist()))
    names = [CLASSES[i] for i in present]
    yb, pb = (y != BENIGN_ID).astype(int), (pred != BENIGN_ID).astype(int)
    p, r, f, _ = precision_recall_fscore_support(yb, pb, average="binary", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=sorted(set(y.tolist())), average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "detection": {"precision": float(p), "recall": float(r), "f1": float(f),
                      "false_positive_rate": float(((pb == 1) & (yb == 0)).sum() / max((yb == 0).sum(), 1))},
        "per_class": classification_report(y, pred, labels=present, target_names=names,
                                           output_dict=True, zero_division=0),
        "confusion_matrix": {"labels": names, "matrix": confusion_matrix(y, pred, labels=present).tolist()},
    }


def _augment(model: nn.Module, attacker: ConstrainedAttack, xb: torch.Tensor, yb: torch.Tensor,
             args, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Append one perturbed copy of each attack packet in the batch."""
    atk = yb != BENIGN_ID
    if not atk.any():
        return xb, yb
    xa, ya = xb[atk].numpy(), yb[atk].numpy()
    if args.defense == "adv":
        model.eval()  # craft with dropout off, as the attacker would see the model
        xp = attacker.pgd(xa, ya, args.defense_eps, steps=args.adv_steps)
        model.train()
    else:
        xp = attacker.noise(xa, args.noise_sigma, args.defense_eps, rng)
    return torch.cat([xb, torch.from_numpy(xp)]), torch.cat([yb, torch.from_numpy(ya)])


def _peak_memory_mb() -> float | None:
    """Peak resident memory of this process, in MB (None if the OS gives no peak)."""
    import psutil

    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)  # Windows
    if peak is None:
        try:
            import resource  # Linux reports kilobytes, macOS bytes

            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak = ru if sys.platform == "darwin" else ru * 1024
        except ImportError:
            return None
    return round(peak / 2**20, 1)


def train(args) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)

    Xtr, ytr = load_split(args.features, "train")
    Xva, yva = load_split(args.features, "val")
    Xte, yte = load_split(args.features, "test")

    counts = np.bincount(ytr, minlength=len(CLASSES)).astype(float)
    weights = np.where(counts > 0, (counts.sum() / (len(CLASSES) * np.maximum(counts, 1))) ** 0.5, 0.0)
    model = MLPDetector(Xtr.mean(0), Xtr.std(0), len(CLASSES), tuple(args.hidden), args.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))

    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    gen = torch.Generator().manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    attacker = ConstrainedAttack(model, Xtr, BENIGN_ID) if args.defense != "none" else None
    best = {"macro_f1": -1.0}
    history = []
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen)
        total = 0.0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            xb, yb = Xt[idx], yt[idx]
            if attacker is not None:
                xb, yb = _augment(model, attacker, xb, yb, args, rng)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val_pred = predict(model, Xva)
        val_f1 = f1_score(yva, val_pred, labels=sorted(set(yva.tolist())), average="macro", zero_division=0)
        history.append({"epoch": epoch, "train_loss": total / len(Xt), "val_macro_f1": float(val_f1),
                        "elapsed_s": round(time.time() - t_start, 1)})
        print(json.dumps(history[-1]), flush=True)
        if val_f1 > best["macro_f1"]:
            best = {"macro_f1": float(val_f1), "epoch": epoch, "state": {k: v.clone() for k, v in model.state_dict().items()}}
        elif epoch - best["epoch"] >= args.patience:
            break
    train_seconds = time.time() - t_start
    model.load_state_dict(best["state"])
    model.eval()

    test_pred = predict(model, Xte)
    metrics = {"test": evaluate(yte, test_pred), "val": evaluate(yva, predict(model, Xva))}

    # Cost: single-packet latency and batched throughput on this CPU.
    with torch.no_grad():
        one = torch.from_numpy(Xte[:1])
        for _ in range(20):
            model(one)
        t = time.perf_counter()
        for _ in range(500):
            model(one)
        latency_ms = (time.perf_counter() - t) / 500 * 1000
        big = torch.from_numpy(Xte[:65536])
        t = time.perf_counter()
        model(big)
        throughput = len(big) / (time.perf_counter() - t)
    n_params = sum(p.numel() for p in model.parameters())
    metrics["cost"] = {
        "params": int(n_params),
        "model_kb": round(sum(b.numel() * b.element_size() for b in model.state_dict().values()) / 1024, 1),
        "latency_ms_single": round(latency_ms, 4),
        "throughput_kpps_batched": round(throughput / 1000, 1),
        "train_seconds": round(train_seconds, 1),
        "best_epoch": best["epoch"],
        "cpu_threads": args.threads,
        "peak_train_mb": _peak_memory_mb(),
    }
    metrics["defense"] = {"name": args.defense, "eps": args.defense_eps,
                          "adv_steps": args.adv_steps, "noise_sigma": args.noise_sigma}
    metrics["history"] = history
    metrics["config"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    metrics["train_class_counts"] = {CLASSES[i]: int(c) for i, c in enumerate(counts) if c}

    args.out.mkdir(parents=True, exist_ok=True)
    save(model, args.out / "model.pt", {"classes": CLASSES})
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the MLP Modbus intrusion detector.")
    parser.add_argument("features", type=Path, help="Folder with train/val/test.npz")
    parser.add_argument("out", type=Path, help="Run output folder")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, nargs="+", default=[256, 128, 64])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--defense", choices=["none", "noise", "adv"], default="none")
    parser.add_argument("--defense-eps", type=float, default=2.0,
                        help="L2 budget (standardized units) of the training perturbations")
    parser.add_argument("--adv-steps", type=int, default=5, help="PGD steps per batch for --defense adv")
    parser.add_argument("--noise-sigma", type=float, default=1.0,
                        help="Gaussian std (standardized units) for --defense noise")
    args = parser.parse_args()
    m = train(args)
    t = m["test"]
    print(json.dumps({"test_accuracy": t["accuracy"], "test_macro_f1": t["macro_f1"],
                      "detection": t["detection"], "cost": m["cost"]}, indent=1))


if __name__ == "__main__":
    main()
