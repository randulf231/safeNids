"""Model features from labeled Modbus packets, plus a leakage-safe split.

Per-packet Modbus/TCP fields cannot reveal delay-response, replay or flooding
attacks, so each packet also gets context from its conversation (the
client/server IP pair), computed per capture *before* any sampling:

* ``log_dt_prev``: log1p of seconds since the previous packet in the same
  direction of the conversation.
* ``log_resp_latency``: for responses, log1p of seconds since the matching
  request (same 4-tuple and TransactionID); 0 for requests.
* ``log_rate_1s``: log1p of packets in the conversation during the last second.
* ``log_tid_jump``: log1p of the absolute change in TransactionID from the
  previous packet in the same direction.

IP addresses, ports, timestamps and raw TransactionIDs are deliberately not
features: they identify hosts or moments, not behavior.

The split is by time within each scenario (first 70 % train, next 15 %
validation, last 15 % test). Per-device and network-wide captures contain
copies of the same packets, so a random row split would leak test packets
into training; a time split keeps every copy on the same side. Copies are
also dropped within each split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nids.labeling import BENIGN, CLASSES, unlabelable_days

READ_COLUMNS = [
    "ts", "src_ip", "dst_ip", "sport", "dport", "ip_len", "ttl", "tcp_flags", "tcp_window",
    "payload_len", "is_request", "mb_tid", "mb_len", "mb_unit", "mb_fc", "mb_exception",
    "mb_addr", "mb_qty", "mb_frames", "mb_len_mismatch", "label", "scenario",
]
FC_VALUES = [1, 2, 3, 4, 5, 6, 15, 16]
TCP_FLAG_BITS = {"syn": 0x02, "fin": 0x01, "rst": 0x04, "psh": 0x08, "ack": 0x10}

BASE_FEATURES = [
    "is_request", "ip_len", "ttl", "tcp_window", "payload_len", "mb_len", "mb_unit",
    "mb_exception", "mb_addr", "mb_qty", "mb_frames", "mb_len_mismatch",
]
FEATURES = (
    BASE_FEATURES
    + [f"fc_{v}" for v in FC_VALUES] + ["fc_other"]
    + [f"flag_{k}" for k in TCP_FLAG_BITS]
    + ["log_dt_prev", "log_resp_latency", "log_rate_1s", "log_tid_jump"]
)
DEDUP_KEY = ["src_ip", "dst_ip", "sport", "dport", "mb_tid", "payload_len", "label", "ts_ms"]


def add_context(df: pd.DataFrame) -> pd.DataFrame:
    """Add conversation-context columns to the packets of one capture."""
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    req = df.is_request.to_numpy() == 1
    client = np.where(req, df.src_ip, df.dst_ip)
    server = np.where(req, df.dst_ip, df.src_ip)
    df["_conv"] = pd.Series(client, dtype=object) + ">" + pd.Series(server, dtype=object)
    df["_dir"] = df["_conv"] + ":" + df.is_request.astype(str)

    g = df.groupby("_dir", sort=False)
    df["log_dt_prev"] = np.log1p(g.ts.diff().fillna(0).clip(lower=0))
    df["log_tid_jump"] = np.log1p(g.mb_tid.diff().abs().fillna(0))

    rate = np.zeros(len(df))
    for idx in df.groupby("_conv", sort=False).indices.values():
        t = df.ts.to_numpy()[idx]
        rate[idx] = np.arange(len(idx)) - np.searchsorted(t, t - 1.0, side="left") + 1
    df["log_rate_1s"] = np.log1p(rate)

    requests = df.loc[req, ["ts", "src_ip", "dst_ip", "sport", "dport", "mb_tid"]].rename(
        columns={"ts": "req_ts", "src_ip": "c_ip", "dst_ip": "s_ip", "sport": "c_port", "dport": "s_port"}
    )
    responses = df.loc[~req, ["ts", "src_ip", "dst_ip", "sport", "dport", "mb_tid"]].rename(
        columns={"src_ip": "s_ip", "dst_ip": "c_ip", "sport": "s_port", "dport": "c_port"}
    )
    latency = np.zeros(len(df))
    if len(requests) and len(responses):
        keys = ["c_ip", "s_ip", "c_port", "s_port", "mb_tid"]
        m = pd.merge_asof(
            responses.reset_index().sort_values("ts"),
            requests.sort_values("req_ts"),
            left_on="ts", right_on="req_ts", by=keys, direction="backward",
        )
        lat = (m.ts - m.req_ts).to_numpy()
        ok = ~np.isnan(lat)
        latency[m["index"].to_numpy()[ok]] = lat[ok]
    df["log_resp_latency"] = np.log1p(np.clip(latency, 0, None))
    return df.drop(columns=["_conv", "_dir"])


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot function codes and TCP flags; keep FEATURES plus bookkeeping columns."""
    out = df.copy()
    for v in FC_VALUES:
        out[f"fc_{v}"] = (out.mb_fc == v).astype(np.int8)
    out["fc_other"] = (~out.mb_fc.isin(FC_VALUES)).astype(np.int8)
    for name, bit in TCP_FLAG_BITS.items():
        out[f"flag_{name}"] = ((out.tcp_flags.clip(lower=0) & bit) > 0).astype(np.int8)
    out["ts_ms"] = (out.ts * 1000).round().astype(np.int64)
    return out[FEATURES + ["label", "scenario", "ts", "ts_ms", "src_ip", "dst_ip", "sport", "dport", "mb_tid"]]


def drop_days(df: pd.DataFrame, days: list[tuple[str, str]]) -> pd.DataFrame:
    """Remove packets of the given (scenario, UTC date) pairs."""
    if not days or df.empty:
        return df
    date = pd.to_datetime(df.ts, unit="s").dt.strftime("%Y-%m-%d")
    bad = np.zeros(len(df), dtype=bool)
    for scenario, day in days:
        bad |= ((df.scenario == scenario) & (date == day)).to_numpy()
    return df[~bad]


def sample_capture(df: pd.DataFrame, benign_frac: float, caps: dict[str, float], rng: np.random.Generator) -> pd.DataFrame:
    """Keep rare attacks whole; subsample benign and very common attack classes."""
    keep = np.ones(len(df), dtype=bool)
    lab = df.label.to_numpy()
    frac = {BENIGN: benign_frac, **caps}
    for name, f in frac.items():
        sel = lab == name
        keep[sel] = rng.random(sel.sum()) < f
    return df[keep]


def time_split(df: pd.DataFrame, fractions=(0.7, 0.15)) -> pd.Series:
    """'train' / 'val' / 'test' by time quantiles within each scenario."""
    split = pd.Series("test", index=df.index, dtype=object)
    for _, g in df.groupby("scenario"):
        t1, t2 = g.ts.quantile([fractions[0], fractions[0] + fractions[1]])
        split[g.index[g.ts <= t1]] = "train"
        split[g.index[(g.ts > t1) & (g.ts <= t2)]] = "val"
    return split


def main() -> None:
    parser = argparse.ArgumentParser(description="Build model features and a time split.")
    parser.add_argument("labeled_dir", type=Path, help="Folder of *.labeled.csv.gz files")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/cic-modbus-2023"),
                        help="Raw dataset, used to find days whose attack logs are unreadable")
    parser.add_argument("--benign-frac", type=float, default=0.05)
    parser.add_argument("--brute-force-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    excluded = unlabelable_days(args.dataset_root)
    print("excluding unlabelable days:", excluded, flush=True)
    parts = []
    files = sorted(args.labeled_dir.glob("*.labeled.csv.gz"))
    for i, f in enumerate(files, 1):
        df = pd.read_csv(f, usecols=READ_COLUMNS)
        if df.empty:
            continue
        # Context first (it needs the neighbouring packets), then drop unknown-label days.
        df = drop_days(encode(add_context(df)), excluded)
        if df.empty:
            continue
        parts.append(sample_capture(df, args.benign_frac, {"brute_force_write": args.brute_force_frac}, rng))
        print(f"[{i}/{len(files)}] {f.name}: {len(df)} -> {len(parts[-1])}", flush=True)

    data = pd.concat(parts, ignore_index=True)
    data["split"] = time_split(data)
    before = len(data)
    data = data.drop_duplicates(subset=DEDUP_KEY + ["split"]).reset_index(drop=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary = {"rows_before_dedup": before, "rows": len(data), "features": FEATURES,
               "excluded_days": [list(d) for d in excluded],
               "benign_frac": args.benign_frac, "brute_force_frac": args.brute_force_frac, "seed": args.seed,
               "counts": data.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict()}
    for name in ("train", "val", "test"):
        part = data[data.split == name]
        y = part.label.map({c: i for i, c in enumerate(CLASSES)})
        if y.isna().any():
            raise ValueError(f"Unknown labels: {sorted(part.label[y.isna()].unique())}")
        np.savez_compressed(args.out_dir / f"{name}.npz",
                            X=part[FEATURES].to_numpy(np.float32), y=y.to_numpy(np.int64),
                            scenario=part.scenario.to_numpy(str), ts=part.ts.to_numpy())
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["counts"], indent=1))


if __name__ == "__main__":
    main()
