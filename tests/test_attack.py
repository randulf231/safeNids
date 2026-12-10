"""The attacks must stay inside the Modbus protocol and only touch mutable fields."""

from __future__ import annotations

import numpy as np
import torch

from nids.attack import (
    IP_OVERHEAD,
    MAX_ADU,
    ConstrainedAttack,
    evasion_rate,
    mutable_spec,
)
from nids.features import FEATURES
from nids.labeling import BENIGN, CLASSES
from nids.model import MLPDetector

BENIGN_ID = CLASSES.index(BENIGN)
IDX = {n: i for i, n in enumerate(FEATURES)}


def _toy():
    rng = np.random.default_rng(0)
    n = 256
    X = rng.random((n, len(FEATURES))).astype(np.float32)
    # Give the byte fields realistic raw values.
    X[:, IDX["payload_len"]] = rng.integers(9, 200, n)
    X[:, IDX["ip_len"]] = X[:, IDX["payload_len"]] + IP_OVERHEAD
    X[:, IDX["mb_len"]] = X[:, IDX["payload_len"]] - 6
    y = rng.integers(0, len(CLASSES), n)
    model = MLPDetector(X.mean(0), X.std(0) + 1e-3, len(CLASSES))
    return model, X, y


def test_only_mutable_and_derived_features_change():
    model, X, y = _toy()
    atk = ConstrainedAttack(model, X, BENIGN_ID)
    X_adv = atk.pgd(X, y, eps=2.0, steps=10)
    changed = np.abs(X_adv - X).max(0) > 1e-6
    allowed = set(mutable_spec()) | {"ip_len", "mb_len"}
    for name, did in zip(FEATURES, changed):
        if name not in allowed:
            assert not did, f"{name} must not change"


def test_directions_respected():
    model, X, y = _toy()
    atk = ConstrainedAttack(model, X, BENIGN_ID)
    X_adv = atk.pgd(X, y, eps=3.0, steps=10)
    # Padding and jitter only increase; rate only decreases.
    for name in ("payload_len", "log_dt_prev", "log_resp_latency"):
        assert (X_adv[:, IDX[name]] >= X[:, IDX[name]] - 1e-5).all()
    assert (X_adv[:, IDX["log_rate_1s"]] <= X[:, IDX["log_rate_1s"]] + 1e-5).all()


def test_byte_coupling_and_adu_limit():
    model, X, y = _toy()
    atk = ConstrainedAttack(model, X, BENIGN_ID)
    X_adv = atk.pgd(X, y, eps=5.0, steps=15)
    extra = X_adv[:, IDX["payload_len"]] - X[:, IDX["payload_len"]]
    # ip_len and mb_len move with payload_len, byte for byte.
    assert np.allclose(X_adv[:, IDX["ip_len"]] - X[:, IDX["ip_len"]], extra, atol=1e-4)
    assert np.allclose(X_adv[:, IDX["mb_len"]] - X[:, IDX["mb_len"]], extra, atol=1e-4)
    # Modbus ADU (payload_len) never exceeds 260 bytes, and padding is whole bytes.
    assert (X_adv[:, IDX["payload_len"]] <= MAX_ADU + 1e-4).all()
    assert np.allclose(extra, np.round(extra), atol=1e-4)
    assert (extra >= -1e-6).all()


def test_budget_is_bounded():
    model, X, y = _toy()
    atk = ConstrainedAttack(model, X, BENIGN_ID)
    eps = 1.5
    X_adv = atk.pgd(X, y, eps=eps, steps=20)
    std = np.where(X.std(0) + 1e-3 > 0, X.std(0) + 1e-3, 1.0)
    l2 = np.linalg.norm((X_adv - X) / std, axis=1)
    # Budget is enforced before padding is rounded to whole bytes, so allow one
    # byte of slack on payload_len (and its two coupled fields).
    byte_slack = float(np.sqrt(3) / std[IDX["payload_len"]])
    assert (l2 <= eps + byte_slack + 1e-3).all()


def test_fgsm_runs_and_reports():
    model, X, y = _toy()
    atk = ConstrainedAttack(model, X, BENIGN_ID)
    X_adv = atk.fgsm(X, y, eps=1.0)
    stats = atk.perturbation(X, X_adv)
    assert stats["l2_mean"] >= 0.0 and stats["l0_mean"] >= 0.0
    det = np.ones(len(X), dtype=bool)
    rate = evasion_rate(model, X_adv, y, BENIGN_ID, det)
    assert 0.0 <= rate <= 1.0


def test_stronger_budget_evades_more():
    torch.manual_seed(0)
    model, X, y = _toy()
    atk = ConstrainedAttack(model, X, BENIGN_ID)
    det = np.ones(len(X), dtype=bool)
    low = evasion_rate(model, atk.pgd(X, y, eps=0.2, steps=10), y, BENIGN_ID, det)
    high = evasion_rate(model, atk.pgd(X, y, eps=4.0, steps=10), y, BENIGN_ID, det)
    assert high >= low


def test_targeted_pgd_keeps_constraints():
    model, X, y = _toy()
    atk = ConstrainedAttack(model, X, BENIGN_ID)
    X_adv = atk.pgd(X, y, eps=3.0, steps=10, targeted=True)
    changed = np.abs(X_adv - X).max(0) > 1e-6
    allowed = set(mutable_spec()) | {"ip_len", "mb_len"}
    assert not any(did for name, did in zip(FEATURES, changed) if name not in allowed)
    assert (X_adv[:, IDX["payload_len"]] >= X[:, IDX["payload_len"]] - 1e-5).all()
    assert (X_adv[:, IDX["log_rate_1s"]] <= X[:, IDX["log_rate_1s"]] + 1e-5).all()
    assert np.allclose(X_adv[:, IDX["ip_len"]], X_adv[:, IDX["payload_len"]] + IP_OVERHEAD)


def test_wasserstein_keeps_protocol_constraints():
    model, X, _ = _toy()
    atk = ConstrainedAttack(model, X, BENIGN_ID)
    X_adv = atk.wasserstein(X, gamma=0.1, steps=30)
    changed = np.abs(X_adv - X).max(0) > 1e-6
    allowed = set(mutable_spec()) | {"ip_len", "mb_len"}
    assert not any(did for name, did in zip(FEATURES, changed) if name not in allowed)
    for name in ("payload_len", "log_dt_prev", "log_resp_latency"):
        assert (X_adv[:, IDX[name]] >= X[:, IDX[name]] - 1e-5).all()
    assert (X_adv[:, IDX["log_rate_1s"]] <= X[:, IDX["log_rate_1s"]] + 1e-5).all()
    extra = X_adv[:, IDX["payload_len"]] - X[:, IDX["payload_len"]]
    assert np.allclose(X_adv[:, IDX["ip_len"]] - X[:, IDX["ip_len"]], extra, atol=1e-4)
    assert np.allclose(X_adv[:, IDX["mb_len"]] - X[:, IDX["mb_len"]], extra, atol=1e-4)
    assert np.allclose(extra, np.round(extra), atol=1e-4)
    assert (X_adv[:, IDX["payload_len"]] <= MAX_ADU + 1e-4).all()


def test_wasserstein_higher_penalty_moves_less():
    torch.manual_seed(0)
    model, X, _ = _toy()
    atk = ConstrainedAttack(model, X, BENIGN_ID)
    cheap = atk.transport_cost(X, atk.wasserstein(X, gamma=10.0, steps=30)).mean()
    free = atk.transport_cost(X, atk.wasserstein(X, gamma=0.0, steps=30)).mean()
    assert cheap <= free + 1e-9


def test_wasserstein_returns_valid_array():
    model, X, _ = _toy()
    atk = ConstrainedAttack(model, X, BENIGN_ID)
    X_adv = atk.wasserstein(X, gamma=1.0, steps=10)
    assert np.isfinite(X_adv).all() and X_adv.shape == X.shape


def test_art_pgd_only_moves_mutable_features():
    from nids.art_check import art_pgd

    model, X, _ = _toy()
    atk = ConstrainedAttack(model, X, BENIGN_ID)
    x0 = X.astype(np.float64)
    x_art = art_pgd(model, atk, x0, eps=2.0, steps=10, batch=128)
    changed = np.abs(x_art - x0).max(0) > 1e-3
    assert not any(did for name, did in zip(FEATURES, changed) if name not in mutable_spec())
    # Budget is in standardized L2 units, as in our own attack.
    l2 = np.linalg.norm((x_art - x0) / atk.std, axis=1)
    assert (l2 <= 2.0 + 1e-3).all()
