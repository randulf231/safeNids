import numpy as np
import pandas as pd
import pytest
import torch

from nids.features import FEATURES, add_context, encode, time_split
from nids.model import MLPDetector, load, save


def _pkts():
    base = dict(ip_len=60, ttl=64, tcp_flags=0x18, tcp_window=502, payload_len=12, mb_len=6, mb_unit=1,
                mb_fc=3, mb_exception=0, mb_addr=0, mb_qty=1, mb_frames=1, mb_len_mismatch=0,
                label="benign", scenario="compromised-ied")
    rows = [
        dict(ts=100.0, src_ip="H", dst_ip="I", sport=4000, dport=502, is_request=1, mb_tid=10),
        dict(ts=100.5, src_ip="H", dst_ip="I", sport=4001, dport=502, is_request=1, mb_tid=11),
        dict(ts=100.6, src_ip="I", dst_ip="H", sport=502, dport=4001, is_request=0, mb_tid=11),
        dict(ts=108.0, src_ip="I", dst_ip="H", sport=502, dport=4000, is_request=0, mb_tid=10),  # delayed
    ]
    return pd.DataFrame([{**base, **r} for r in rows])


def test_add_context_latency_rate_and_tid_jump():
    df = add_context(_pkts())
    lat = dict(zip(df.ts, np.expm1(df.log_resp_latency)))
    assert lat[100.6] == pytest.approx(0.1)
    assert lat[108.0] == pytest.approx(8.0)
    assert lat[100.0] == 0
    rate = dict(zip(df.ts, np.expm1(df.log_rate_1s).round()))
    assert (rate[100.0], rate[100.5], rate[100.6], rate[108.0]) == (1, 2, 3, 1)
    jump = dict(zip(df.ts, np.expm1(df.log_tid_jump).round()))
    assert jump[100.5] == 1 and jump[108.0] == 1  # responses 11 -> 10


def test_encode_one_hots_and_columns():
    e = encode(add_context(_pkts()))
    assert list(e.columns[: len(FEATURES)]) == FEATURES
    assert (e.fc_3 == 1).all() and (e.fc_other == 0).all()
    assert (e.flag_psh == 1).all() and (e.flag_syn == 0).all()


def test_time_split_is_per_scenario_and_ordered():
    df = pd.DataFrame({"ts": np.r_[np.arange(100.0), np.arange(1000.0, 1020.0)],
                       "scenario": ["a"] * 100 + ["b"] * 20})
    s = time_split(df)
    for scen in ("a", "b"):
        part = df[df.scenario == scen].assign(split=s)
        assert set(part.split) == {"train", "val", "test"}
        assert part[part.split == "train"].ts.max() < part[part.split == "val"].ts.min()
        assert part[part.split == "val"].ts.max() < part[part.split == "test"].ts.min()


def test_model_standardizes_inside_and_round_trips(tmp_path):
    mean, std = np.array([10.0, 0.0]), np.array([2.0, 0.0])
    model = MLPDetector(mean, std, n_classes=3, hidden=(4,))
    z = model.net[0](torch.tensor([[12.0, 5.0]]))
    assert torch.allclose(z, torch.tensor([[1.0, 5.0]]))  # zero std -> left unscaled
    save(model, tmp_path / "m.pt")
    loaded, _ = load(tmp_path / "m.pt")
    x = torch.randn(5, 2)
    model.eval()
    assert torch.allclose(model(x), loaded(x))
