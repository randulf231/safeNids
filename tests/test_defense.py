"""Defended training runs, and the noise baseline stays in the attacker's feasible region."""

from __future__ import annotations

import argparse

import numpy as np
import pytest

from nids.attack import MAX_ADU, ConstrainedAttack, mutable_spec
from nids.features import FEATURES
from nids.labeling import BENIGN, CLASSES
from nids.model import MLPDetector
from nids.train import train

BENIGN_ID = CLASSES.index(BENIGN)
IDX = {n: i for i, n in enumerate(FEATURES)}


def _data(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    X = rng.random((n, len(FEATURES))).astype(np.float32)
    X[:, IDX["payload_len"]] = rng.integers(9, 200, n)
    X[:, IDX["ip_len"]] = X[:, IDX["payload_len"]] + 52
    X[:, IDX["mb_len"]] = X[:, IDX["payload_len"]] - 6
    y = np.where(rng.random(n) < 0.7, BENIGN_ID, rng.integers(1, len(CLASSES), n))
    return X, y.astype(np.int64)


def test_noise_stays_in_feasible_region():
    rng = np.random.default_rng(0)
    X, y = _data(300, rng)
    model = MLPDetector(X.mean(0), X.std(0) + 1e-3, len(CLASSES))
    atk = ConstrainedAttack(model, X, BENIGN_ID)
    Xn = atk.noise(X, sigma=2.0, eps=2.0, rng=rng)
    allowed = set(mutable_spec()) | {"ip_len", "mb_len"}
    moved = np.abs(Xn - X).max(0) > 1e-6
    assert not any(m for name, m in zip(FEATURES, moved) if name not in allowed)
    assert (Xn[:, IDX["payload_len"]] >= X[:, IDX["payload_len"]]).all()
    assert (Xn[:, IDX["payload_len"]] <= MAX_ADU).all()
    assert (Xn[:, IDX["log_rate_1s"]] <= X[:, IDX["log_rate_1s"]] + 1e-6).all()
    assert moved.any(), "noise should move something"


def test_robust_detection_keeps_false_positives():
    from nids.summarize import robust_detection

    det = {"recall": 0.9, "false_positive_rate": 0.01}
    clean = robust_detection(det, n_attacks=100, n_benign=1000, evasion=0.0)
    hit = robust_detection(det, n_attacks=100, n_benign=1000, evasion=0.5)
    assert abs(clean["recall"] - 0.9) < 1e-9 and abs(hit["recall"] - 0.45) < 1e-9
    # 90 TP and 10 FP clean; 45 TP and the same 10 FP under attack.
    assert abs(clean["precision"] - 0.9) < 1e-9 and abs(hit["precision"] - 45 / 55) < 1e-9
    assert hit["f1"] < clean["f1"]


def test_stats_mean_and_sample_std():
    from nids.summarize import stats

    s = stats([1.0, 2.0, 3.0])
    assert s == {"mean": 2.0, "std": 1.0, "n": 3}
    assert stats([None])["n"] == 0


@pytest.mark.parametrize("defense", ["none", "noise", "adv"])
def test_train_with_each_defense(tmp_path, defense):
    rng = np.random.default_rng(1)
    feats = tmp_path / "features"
    feats.mkdir()
    for name, n in (("train", 600), ("val", 200), ("test", 200)):
        X, y = _data(n, rng)
        np.savez(feats / f"{name}.npz", X=X, y=y)
    args = argparse.Namespace(
        features=feats, out=tmp_path / defense, seed=0, epochs=2, patience=4, batch=128, lr=1e-3,
        hidden=[16], dropout=0.1, threads=1, defense=defense, defense_eps=2.0, adv_steps=2, noise_sigma=1.0,
    )
    m = train(args)
    assert m["defense"]["name"] == defense
    assert (tmp_path / defense / "model.pt").exists()
    assert m["cost"]["peak_train_mb"] is None or m["cost"]["peak_train_mb"] > 0
    assert 0.0 <= m["test"]["detection"]["f1"] <= 1.0
