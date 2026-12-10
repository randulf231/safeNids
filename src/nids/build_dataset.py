"""Build labeled per-packet CSVs from CIC-Modbus-2023 captures.

Example (PowerShell, from the repository root):

    $env:PYTHONPATH = ".\\src"
    python -m nids.build_dataset data\\raw\\cic-modbus-2023 data\\processed --glob "attack/compromised-scada/ied1a/*/*-0.pcap.gz"

One ``<capture>.labeled.csv.gz`` is written per capture, plus ``summary.json``
with label counts and how many attack windows were matched by at least one
packet in each capture.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nids.labeling import (
    COMPROMISED_IED_IP,
    build_windows,
    label_packets,
    load_attack_logs,
    scenario_of,
)
from nids.pcap_modbus import COLUMNS, iter_packets


def load_capture(pcap: Path, modbus_only: bool = False) -> pd.DataFrame:
    rows = [
        tuple(getattr(r, c) for c in COLUMNS)
        for r in iter_packets(pcap)
        if r.is_modbus or not modbus_only
    ]
    return pd.DataFrame.from_records(rows, columns=COLUMNS)


def window_coverage(packets: pd.DataFrame, windows: pd.DataFrame, scenario: str, tol: float) -> dict:
    """Of the windows inside this capture's time span, how many got at least one packet."""
    if packets.empty or scenario in ("benign", "external"):
        return {}
    w = windows[
        (windows.scenario == scenario)
        & (windows.end >= packets.ts.min())
        & (windows.start <= packets.ts.max())
    ]
    stats = {}
    if scenario == "compromised-ied":
        resp = packets[(packets.src_ip == COMPROMISED_IED_IP) & (packets.is_request == 0) & (packets.is_modbus == 1)]
        if resp.empty:
            return {}
        groups = resp.groupby(["dst_ip", "mb_tid"]).ts.apply(np.asarray).to_dict()
        for target, wt in w.groupby("target_ip"):
            matched = 0
            for tid, start, end in wt[["tid", "start", "end"]].itertuples(index=False):
                t = groups.get((target, int(tid))) if not pd.isna(tid) else None
                matched += int(t is not None and ((t >= start - tol) & (t <= end + tol)).any())
            stats[target] = {"windows": int(len(wt)), "matched": matched}
        return stats
    for target, wt in w.groupby("target_ip"):
        sel = packets[
            (packets.is_modbus == 1)
            & (((packets.dst_ip == target) & (packets.is_request == 1))
               | ((packets.src_ip == target) & (packets.is_request == 0)))
        ]
        if sel.empty:
            continue  # this capture does not see that target
        t = np.sort(sel.ts.to_numpy())
        lo = np.searchsorted(t, wt.start.to_numpy() - tol, "left")
        hi = np.searchsorted(t, wt.end.to_numpy() + tol, "right")
        stats[target] = {"windows": int(len(wt)), "matched": int((hi > lo).sum())}
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and label CIC-Modbus-2023 captures.")
    parser.add_argument("dataset_root", type=Path, help="Folder containing 'Modbus Dataset'")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--glob", default="**/*.pcap.gz", help="Captures to process, relative to 'Modbus Dataset'")
    parser.add_argument("--tolerance", type=float, default=0.5, help="Seconds added around each window")
    parser.add_argument("--modbus-only", action="store_true", help="Keep only Modbus/TCP packets")
    args = parser.parse_args()

    events, dropped = load_attack_logs(args.dataset_root)
    windows = build_windows(events)
    base = args.dataset_root / "Modbus Dataset"
    pcaps = sorted(base.glob(args.glob))
    if not pcaps:
        parser.error(f"No captures match {args.glob!r} under {base}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "log_rows_dropped_bad_timestamp": dropped,
        "windows": int(len(windows)),
        "windows_paired": int(windows.paired.sum()),
        "tolerance_s": args.tolerance,
        "captures": [],
    }
    for pcap in pcaps:
        t0 = time.time()
        rel = pcap.relative_to(base)
        scenario = scenario_of(rel)
        packets = load_capture(pcap, args.modbus_only)
        packets["label"] = label_packets(packets, scenario, windows, events, args.tolerance)
        packets["scenario"] = scenario
        packets["capture"] = str(rel).replace("\\", "/")
        out = args.out_dir / (str(rel).replace("\\", "__").replace("/", "__").replace(" ", "_")
                              .removesuffix(".pcap.gz") + ".labeled.csv.gz")
        packets.to_csv(out, index=False, compression="gzip")
        entry = {
            "capture": packets["capture"].iat[0] if len(packets) else str(rel),
            "scenario": scenario,
            "packets": int(len(packets)),
            "labels": {k: int(v) for k, v in packets["label"].value_counts().items()},
            "window_coverage": window_coverage(packets, windows, scenario, args.tolerance),
            "seconds": round(time.time() - t0, 1),
            "output": out.name,
        }
        summary["captures"].append(entry)
        print(json.dumps(entry))
    # Merge with an earlier summary so partial rebuilds (--glob) keep other captures.
    summary_path = args.out_dir / "summary.json"
    if summary_path.exists():
        rebuilt = {c["capture"] for c in summary["captures"]}
        old = json.loads(summary_path.read_text())
        summary["captures"] = [c for c in old.get("captures", []) if c["capture"] not in rebuilt] + summary["captures"]
    summary["captures"].sort(key=lambda c: c["capture"])
    summary_path.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
