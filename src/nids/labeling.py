"""Turn CIC-Modbus-2023 attack logs into packet labels.

The dataset ships raw captures plus attack-tool logs, not labeled flows. Log
timestamps line up with capture timestamps to well under a millisecond (checked
on compromised-scada / IED1A), so labels come from time windows:

* Each log line starting an attack opens a window; the matching "Complete" /
  "Sending response" line for the same scenario, target and attack family
  closes it. A start with no end gets ``default_duration`` seconds.
* Compromised SCADA: a Modbus packet is labeled with a window's family when
  its timestamp falls in the window (widened by ``tolerance``) and it is a
  request *to* the window's target IED or a response *from* it.
* Compromised IED: the logged target is the HMI that polls, and the attack
  lives in the poisoned *responses* of the compromised IED
  (``COMPROMISED_IED_IP``). The log's TransactionID is the HMI's request ID, so
  a packet is labeled when it is a response from the compromised IED to the
  target carrying that TransactionID inside the window. The HMI's own request
  stays benign. (Checked on trust-scada-hmi captures: every TransactionID
  match was IED1B -> HMI, within a few milliseconds of the log time.)
* In the external scenario the attacker has its own address, so every packet
  to or from ``EXTERNAL_ATTACKER_IP`` is an attack, attributed to the most
  recent logged attack family.
* Captures under ``benign/`` are all labeled benign.

Rows whose timestamps were damaged (the date and hour are missing, as in
``03-21-2023-1-original.csv``) are dropped and counted, never guessed.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

BENIGN = "benign"
EXTERNAL_ATTACKER_IP = "185.175.0.7"
COMPROMISED_IED_IP = "185.175.0.5"  # IED1B, the dataset's non-secure IED
SCENARIOS = ("external", "compromised-ied", "compromised-scada")

# Ordered: first matching pattern wins.
_FAMILY_PATTERNS = [
    ("recon", r"^recon"),
    ("query_flooding", r"query flood"),
    ("payload_injection", r"payload inj"),
    ("length_manipulation", r"length manip"),
    ("false_data_injection", r"false data"),
    ("frame_stacking", r"frame stacking|stacked modbus"),
    ("brute_force_write", r"brute force"),
    ("replay", r"replay"),
    ("delay_response", r"delay"),
]
_END_PATTERN = re.compile(r"complete|sending response to client", re.IGNORECASE)

ATTACK_FAMILIES = [name for name, _ in _FAMILY_PATTERNS]
CLASSES = [BENIGN, *ATTACK_FAMILIES]


def attack_family(text: str) -> str | None:
    t = str(text).strip().lower()
    for name, pattern in _FAMILY_PATTERNS:
        if re.search(pattern, t):
            return name
    return None


def load_attack_logs(dataset_root: str | Path) -> tuple[pd.DataFrame, int]:
    """Read every attack-log CSV; return (events, rows_dropped_for_bad_timestamps).

    ``dataset_root`` is the folder that contains ``Modbus Dataset``.
    """
    attack_dir = Path(dataset_root) / "Modbus Dataset" / "attack"
    frames = []
    for csv_path in sorted(attack_dir.rglob("*.csv")):
        scenario = csv_path.relative_to(attack_dir).parts[0]
        frame = pd.read_csv(csv_path, dtype=str)
        frame["scenario"] = scenario
        frame["source_file"] = str(csv_path.relative_to(attack_dir))
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No attack logs under {attack_dir}")
    logs = pd.concat(frames, ignore_index=True)
    if "TargetIP" not in logs:
        logs["TargetIP"] = np.nan
    if "TransactionID" not in logs:
        logs["TransactionID"] = np.nan

    t = pd.to_datetime(logs["Timestamp"], format="%Y-%m-%d %H:%M:%S.%f", errors="coerce")
    dropped = int(t.isna().sum())
    events = pd.DataFrame(
        {
            "scenario": logs["scenario"],
            "t": t.astype("int64") / 1e9,
            "target_ip": logs["TargetIP"],
            "family": logs["Attack"].map(attack_family),
            "is_end": logs["Attack"].str.contains(_END_PATTERN, na=False),
            "tid": pd.to_numeric(logs["TransactionID"], errors="coerce"),
            "raw": logs["Attack"],
            "source_file": logs["source_file"],
        }
    )[t.notna()]
    events = events.dropna(subset=["family"])
    return events.sort_values("t", kind="stable").reset_index(drop=True), dropped


def unlabelable_days(dataset_root: str | Path) -> list[tuple[str, str]]:
    """(scenario, 'YYYY-MM-DD') pairs whose attack log has unreadable timestamps.

    Attacks logged in such a file cannot be placed in time, so every packet of
    that scenario on that day has an unknown label and must be left out of
    training and evaluation. The day comes from the log's MM-DD-YYYY folder.
    """
    attack_dir = Path(dataset_root) / "Modbus Dataset" / "attack"
    days = set()
    for csv_path in sorted(attack_dir.rglob("*.csv")):
        ts = pd.read_csv(csv_path, usecols=["Timestamp"], dtype=str)["Timestamp"]
        if pd.to_datetime(ts, format="%Y-%m-%d %H:%M:%S.%f", errors="coerce").isna().any():
            m = re.fullmatch(r"(\d{2})-(\d{2})-(\d{4})", csv_path.parent.name)
            if not m:
                raise ValueError(f"Bad timestamps in {csv_path} and no date folder to exclude")
            scenario = csv_path.relative_to(attack_dir).parts[0]
            days.add((scenario, f"{m[3]}-{m[1]}-{m[2]}"))
    return sorted(days)


def build_windows(
    events: pd.DataFrame, default_duration: float = 1.0, max_duration: float = 600.0
) -> pd.DataFrame:
    """Pair start and end events into [start, end] windows per scenario/target/family."""
    out = []
    keys = ["scenario", "target_ip", "family"]
    for key, group in events.groupby(keys, dropna=False, sort=False):
        pending: list[tuple[float, float]] = []  # (start time, start TransactionID)
        for t, is_end, tid in zip(group["t"].to_numpy(), group["is_end"].to_numpy(), group["tid"].to_numpy()):
            if not is_end:
                pending.append((t, tid))
                continue
            if pending:
                start, start_tid = pending.pop(0)
                if t - start <= max_duration:
                    out.append((*key, start, t, True, start_tid))
                else:
                    out.append((*key, start, start + default_duration, False, start_tid))
        out.extend((*key, s, s + default_duration, False, tid) for s, tid in pending)
    windows = pd.DataFrame(out, columns=[*keys, "start", "end", "paired", "tid"])
    return windows.sort_values("start", kind="stable").reset_index(drop=True)


def _assign(ts: np.ndarray, starts: np.ndarray, ends: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Label each timestamp with the window containing it ('' if none).

    Where windows overlap, the later-starting window wins.
    """
    order = np.argsort(ts, kind="stable")
    ts_sorted = ts[order]
    lo = np.searchsorted(ts_sorted, starts, side="left")
    hi = np.searchsorted(ts_sorted, ends, side="right")
    result_sorted = np.full(len(ts), "", dtype=object)
    for k in np.argsort(starts, kind="stable"):
        if hi[k] > lo[k]:
            result_sorted[lo[k] : hi[k]] = labels[k]
    result = np.empty_like(result_sorted)
    result[order] = result_sorted
    return result


def label_packets(
    packets: pd.DataFrame,
    scenario: str,
    windows: pd.DataFrame | None = None,
    events: pd.DataFrame | None = None,
    tolerance: float = 0.5,
) -> pd.Series:
    """Return a label per packet row (columns from ``nids.pcap_modbus.COLUMNS``)."""
    labels = pd.Series(BENIGN, index=packets.index, dtype=object)
    if scenario == "benign":
        return labels
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}; expected benign or one of {SCENARIOS}")

    ts = packets["ts"].to_numpy(dtype=float)
    if scenario == "external":
        if events is None:
            raise ValueError("External scenario needs the attack events")
        ev = events[(events.scenario == "external") & ~events.is_end]
        mask = ((packets.src_ip == EXTERNAL_ATTACKER_IP) | (packets.dst_ip == EXTERNAL_ATTACKER_IP)).to_numpy()
        fam = np.full(len(ts), "external_unattributed", dtype=object)
        if len(ev):
            idx = np.searchsorted(ev.t.to_numpy(), ts + tolerance, side="right") - 1
            fam[idx >= 0] = ev.family.to_numpy()[idx[idx >= 0]]
        labels[mask] = fam[mask]
        return labels

    if windows is None:
        raise ValueError(f"Scenario {scenario!r} needs attack windows")
    win = windows[windows.scenario == scenario]
    is_mb = packets["is_modbus"].to_numpy() == 1

    if scenario == "compromised-ied":
        cand = is_mb & (packets.src_ip == COMPROMISED_IED_IP).to_numpy() & (packets.is_request == 0).to_numpy()
        idx = np.flatnonzero(cand)
        if not len(idx):
            return labels
        sub = packets.iloc[idx]
        groups = sub.groupby([sub.dst_ip.to_numpy(), sub.mb_tid.to_numpy()]).indices
        for target, tid, start, end, family in win[["target_ip", "tid", "start", "end", "family"]].itertuples(index=False):
            if pd.isna(tid):
                continue
            pos = groups.get((target, int(tid)))
            if pos is None:
                continue
            rows = idx[pos]
            inside = (ts[rows] >= start - tolerance) & (ts[rows] <= end + tolerance)
            labels.iloc[rows[inside]] = family
        return labels

    for target, w in win.groupby("target_ip"):
        toward = (packets.dst_ip == target).to_numpy() & (packets.is_request == 1).to_numpy()
        back = (packets.src_ip == target).to_numpy() & (packets.is_request == 0).to_numpy()
        mask = is_mb & (toward | back)
        if not mask.any():
            continue
        fam = _assign(
            ts[mask],
            w.start.to_numpy() - tolerance,
            w.end.to_numpy() + tolerance,
            w.family.to_numpy(),
        )
        sel = np.flatnonzero(mask)[fam != ""]
        labels.iloc[sel] = fam[fam != ""]
    return labels


def scenario_of(pcap_path: str | Path) -> str:
    """Infer 'benign' or an attack scenario from a capture's path."""
    parts = [p.lower() for p in Path(pcap_path).parts]
    if "benign" in parts:
        return "benign"
    for s in SCENARIOS:
        if s in parts:
            return s
    raise ValueError(f"Cannot infer scenario from path: {pcap_path}")
