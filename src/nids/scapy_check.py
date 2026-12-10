"""Problem-space check: rebuild adversarial packets with Scapy and verify they are valid Modbus/TCP.

    python -m nids.scapy_check data/processed/features experiments/runs data/processed/modbus \
        "data/raw/cic-modbus-2023/Modbus Dataset" experiments/scapy_check --seed 0 --n 300

The attacks work on feature vectors. This script checks that the evading vectors
correspond to packets an attacker could actually put on the wire:

1. Craft ART-PGD (projected, epsilon 4) and Wasserstein (gamma 1) packets against
   one undefended model and keep a random sample of those that evade.
2. Find each packet's original frame in the raw CIC-Modbus-2023 capture.
3. Apply the change with Scapy: append zero padding after the PDU and raise the
   MBAP length field by the same number of bytes, set the transaction ID, and
   delay the timestamp. IP length and IP/TCP checksums are recomputed by Scapy.
4. Re-parse every rebuilt frame with Scapy's Modbus layer and with our own
   parser, and check: checksums valid, frame at most 260 bytes, MBAP length
   consistent with the bytes present, function code / unit / address /
   quantity unchanged, and the per-packet features (ip_len, payload_len, mb_len)
   equal to the adversarial feature vector.

Writes ``original.pcap`` and ``adversarial.pcap`` (open them in Wireshark) and
``summary.json`` into the output folder.
"""
from __future__ import annotations

import argparse
import gzip
import json
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from nids.art_check import art_pgd
from nids.attack import MAX_ADU, ConstrainedAttack, _predict
from nids.features import FEATURES
from nids.labeling import BENIGN, CLASSES
from nids.model import load
from nids.pcap_modbus import _PCAP_MAGIC, LINKTYPE_ETHERNET, LINKTYPE_LINUX_SLL, parse_modbus

BENIGN_ID = CLASSES.index(BENIGN)
IDX = {n: i for i, n in enumerate(FEATURES)}


# -- raw frames -----------------------------------------------------------------
def read_frames(path: Path, wanted: set[float]) -> tuple[int, dict[float, list[bytes]]]:
    """Raw link-layer frames whose timestamp is in ``wanted`` (same ts arithmetic as our parser)."""
    out: dict[float, list[bytes]] = defaultdict(list)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as fh:
        header = fh.read(24)
        endian, tick = _PCAP_MAGIC[header[:4]]
        linktype = struct.unpack(endian + "I", header[20:24])[0]
        rec = struct.Struct(endian + "IIII")
        while True:
            hdr = fh.read(16)
            if len(hdr) < 16:
                break
            sec, frac, incl, _ = rec.unpack(hdr)
            data = fh.read(incl)
            if len(data) < incl:
                break
            ts = sec + frac * tick
            if ts in wanted:
                out[ts].append(data)
    return linktype, out


# -- raw-byte helpers -------------------------------------------------------------
# Scapy's Modbus layer moves bytes past the PDU it understands into a Padding layer,
# and re-building a dissected packet drops that layer. So frames are kept as raw
# bytes, Scapy only builds the modified frame once from a Raw payload, and all
# checks read the bytes directly, as Wireshark does.

def _ip_offset(frame: bytes, linktype: int) -> int:
    if linktype == LINKTYPE_ETHERNET:
        off, et_at = 14, 12
    elif linktype == LINKTYPE_LINUX_SLL:
        off, et_at = 16, 14
    else:
        raise ValueError(f"link type {linktype}")
    if struct.unpack_from(">H", frame, et_at)[0] == 0x8100:
        off += 4
    return off


def tcp_payload(frame: bytes, linktype: int) -> bytes:
    """TCP payload bounded by the IP total length (ignores any link-layer trailer)."""
    ip = frame[_ip_offset(frame, linktype):]
    ihl = (ip[0] & 0x0F) * 4
    total = struct.unpack_from(">H", ip, 2)[0]
    thl = (ip[ihl + 12] >> 4) * 4
    return ip[ihl + thl: total]


def _csum(data: bytes) -> int:
    if len(data) % 2:
        data += b"\x00"
    total = sum(struct.unpack(f">{len(data) // 2}H", data))
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return total


def checksums_valid(frame: bytes, linktype: int) -> tuple[bool, bool]:
    """Independent (non-Scapy) check of the IPv4 header and TCP checksums."""
    ip = frame[_ip_offset(frame, linktype):]
    ihl = (ip[0] & 0x0F) * 4
    total = struct.unpack_from(">H", ip, 2)[0]
    ip_ok = _csum(ip[:ihl]) == 0xFFFF
    seg = ip[ihl:total]
    pseudo = ip[12:20] + struct.pack(">BBH", 0, 6, len(seg))
    tcp_ok = _csum(pseudo + seg) == 0xFFFF
    return ip_ok, tcp_ok


def _layer_cls(linktype: int):
    from scapy.layers.l2 import CookedLinux, Ether
    if linktype == LINKTYPE_ETHERNET:
        return Ether
    if linktype == LINKTYPE_LINUX_SLL:
        return CookedLinux
    raise ValueError(f"link type {linktype}")


def rebuild(frame: bytes, linktype: int, pad: int, new_tid: int | None) -> bytes:
    """Pad the Modbus PDU by ``pad`` zero bytes (MBAP length +pad), optionally set the TID.

    Built with Scapy: the TCP payload is replaced by a Raw layer and Scapy
    recomputes the IP total length and the IP and TCP checksums."""
    from scapy.layers.inet import IP, TCP
    from scapy.packet import Raw

    payload = bytearray(tcp_payload(frame, linktype))
    if pad > 0:
        # Pad the last MBAP frame so stacked frames still parse; for one frame this is the first.
        off, last = 0, 0
        while len(payload) - off >= 7:
            last = off
            length = struct.unpack_from(">H", payload, off + 4)[0]
            if length < 2 or off + 6 + length > len(payload):
                break
            off += 6 + length
        length = struct.unpack_from(">H", payload, last + 4)[0]
        struct.pack_into(">H", payload, last + 4, length + pad)
        payload += b"\x00" * pad
    if new_tid is not None:
        struct.pack_into(">H", payload, 0, new_tid & 0xFFFF)
    pkt = _layer_cls(linktype)(frame)
    pkt[TCP].remove_payload()
    pkt[TCP].add_payload(Raw(bytes(payload)))
    del pkt[IP].len, pkt[IP].chksum, pkt[TCP].chksum
    return bytes(pkt)


def verify(orig: bytes, adv: bytes, linktype: int, x_adv: np.ndarray) -> dict[str, bool]:
    """Checks on one rebuilt frame; every value should be True."""
    from scapy.contrib.modbus import ModbusADURequest, ModbusADUResponse

    ip_ok, tcp_ok = checksums_valid(adv, linktype)
    pay_new, pay_old = tcp_payload(adv, linktype), tcp_payload(orig, linktype)
    p_new, p_old = parse_modbus(pay_new), parse_modbus(pay_old)
    dissected = _layer_cls(linktype)(adv)
    ip_len = struct.unpack_from(">H", adv, _ip_offset(adv, linktype) + 2)[0]
    return {
        "ip_checksum_valid": ip_ok,
        "tcp_checksum_valid": tcp_ok,
        "scapy_decodes_modbus": bool(dissected.haslayer(ModbusADURequest)
                                     or dissected.haslayer(ModbusADUResponse)),
        "adu_le_260": len(pay_new) <= MAX_ADU,
        "mbap_length_consistent": p_new["mb_len_mismatch"] <= p_old["mb_len_mismatch"],
        "pdu_fields_unchanged": all(p_new.get(k) == p_old.get(k)
                                    for k in ("mb_fc", "mb_unit", "mb_addr", "mb_qty", "mb_exception")),
        "features_match": (ip_len == round(x_adv[IDX["ip_len"]])
                           and len(pay_new) == round(x_adv[IDX["payload_len"]])
                           and p_new.get("mb_len") == round(x_adv[IDX["mb_len"]])),
    }


def write_pcap(path: Path, linktype: int, frames: list[tuple[float, bytes]]) -> None:
    """Classic libpcap file (microsecond timestamps), readable by Wireshark."""
    with open(path, "wb") as fh:
        fh.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, linktype))
        for ts, data in sorted(frames, key=lambda f: f[0]):
            sec = int(ts)
            usec = int(round((ts - sec) * 1e6))
            if usec == 1_000_000:
                sec, usec = sec + 1, 0
            fh.write(struct.pack("<IIII", sec, usec, len(data), len(data)))
            fh.write(data)


# -- driver ---------------------------------------------------------------------
def _locate(rows: pd.DataFrame, modbus_dir: Path) -> pd.DataFrame:
    """Add the capture each test row came from, by matching scenario + timestamp."""
    want = set(rows["ts"].tolist())
    found = []
    for f in sorted(modbus_dir.glob("*.labeled.csv.gz")):
        if not any(s in f.name for s in rows["scenario"].unique()):
            continue
        df = pd.read_csv(f, usecols=["ts", "capture", "payload_len", "is_modbus"])
        df = df[df["is_modbus"].eq(1) & df["ts"].isin(want)]
        if len(df):
            found.append(df[["ts", "capture", "payload_len"]])
    cap = pd.concat(found).drop_duplicates(["ts", "payload_len"])
    return rows.merge(cap, on=["ts", "payload_len"], how="left")


def run(features: Path, runs: Path, modbus_dir: Path, raw_dir: Path, out: Path, seed: int, n: int,
        eps: float, gamma: float) -> dict:
    from scapy.all import load_contrib
    load_contrib("modbus")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Xtr = np.load(features / "train.npz", allow_pickle=False)["X"]
    te = np.load(features / "test.npz", allow_pickle=False)
    Xte, yte, ts, scen = te["X"], te["y"], te["ts"], te["scenario"]
    model = load(runs / f"none_seed{seed}" / "model.pt")[0]
    atk = ConstrainedAttack(model, Xtr, BENIGN_ID)
    det = np.flatnonzero((yte != BENIGN_ID) & (_predict(model, Xte) != BENIGN_ID))
    x0 = Xte[det].astype(np.float64)

    crafted = {
        "art_pgd": atk._finalize(atk._budget_project(atk._project_raw(art_pgd(model, atk, x0, eps, 100, 4096), x0),
                                                     x0, eps), x0),
        "wasserstein": atk.wasserstein(x0, gamma).astype(np.float64),
    }
    summary: dict = {"seed": seed, "epsilon": eps, "gamma": gamma, "attacks": {}}
    out.mkdir(parents=True, exist_ok=True)
    all_orig: dict[int, list] = defaultdict(list)
    all_adv: dict[int, list] = defaultdict(list)
    for name, xa in crafted.items():
        ev = np.flatnonzero(_predict(model, xa.astype(np.float32)) == BENIGN_ID)
        pick = rng.choice(ev, size=min(n, len(ev)), replace=False)
        rows = pd.DataFrame({"i": pick, "ts": ts[det][pick], "scenario": scen[det][pick],
                             "payload_len": x0[pick, IDX["payload_len"]].round().astype(int)})
        rows = _locate(rows, modbus_dir)
        checks: dict[str, int] = defaultdict(int)
        notes: dict[str, int] = defaultdict(int)
        built = 0
        for cap, grp in rows.dropna(subset=["capture"]).groupby("capture"):
            linktype, frames = read_frames(raw_dir / cap, set(grp["ts"]))
            for r in grp.itertuples():
                cands = [f for f in frames.get(r.ts, []) if len(tcp_payload(f, linktype)) == r.payload_len]
                if not cands:
                    notes["frame_not_found"] += 1
                    continue
                x_o, x_a = x0[r.i], xa[r.i]
                pad = int(round(x_a[IDX["payload_len"]] - x_o[IDX["payload_len"]]))
                orig = cands[0]
                tid_old = struct.unpack_from(">H", tcp_payload(orig, linktype), 0)[0]
                # Transaction-ID jump: keep the previous TID implied by the clean jump and
                # move forward by the adversarial jump instead (16-bit wrap).
                j_old = np.expm1(x_o[IDX["log_tid_jump"]])
                j_new = np.expm1(x_a[IDX["log_tid_jump"]])
                tid_changed = abs(j_new - j_old) > 0.5
                new_tid = int(round(tid_old - j_old + j_new)) % 65536 if tid_changed else None
                if tid_changed and x_o[IDX["is_request"]] == 0:
                    notes["response_tid_changed"] += 1  # a server reply must echo the request TID
                if j_new > 65535:
                    notes["tid_jump_out_of_range"] += 1
                delay = max(0.0, np.expm1(x_a[IDX["log_dt_prev"]]) - np.expm1(x_o[IDX["log_dt_prev"]]))
                if delay > 0:
                    notes["delayed"] += 1
                if pad > 0:
                    notes["padded"] += 1
                adv = rebuild(orig, linktype, pad, new_tid)
                res = verify(orig, adv, linktype, x_a)
                for k, v in res.items():
                    checks[k] += int(v)
                built += 1
                all_orig[linktype].append((r.ts, orig))
                all_adv[linktype].append((r.ts + delay, adv))  # jitter: sent later
        summary["attacks"][name] = {"evading": int(len(ev)), "sampled": int(len(pick)),
                                    "rebuilt": built, "checks_passed": dict(checks), "notes": dict(notes)}
        print(name, json.dumps(summary["attacks"][name]), flush=True)
    for lt in all_orig:
        suffix = "" if len(all_orig) == 1 else f"_linktype{lt}"
        write_pcap(out / f"original{suffix}.pcap", lt, all_orig[lt])
        write_pcap(out / f"adversarial{suffix}.pcap", lt, all_adv[lt])
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Rebuild adversarial packets with Scapy and verify them.")
    p.add_argument("features", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("modbus_dir", type=Path)
    p.add_argument("raw_dir", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--eps", type=float, default=4.0)
    p.add_argument("--gamma", type=float, default=1.0)
    a = p.parse_args()
    run(a.features, a.runs, a.modbus_dir, a.raw_dir, a.out, a.seed, a.n, a.eps, a.gamma)


if __name__ == "__main__":
    main()
