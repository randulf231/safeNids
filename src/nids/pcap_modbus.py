"""Fast, dependency-free extraction of per-packet Modbus/TCP features from pcap files.

Scapy is far too slow for the tens of millions of packets in CIC-Modbus-2023, so
this module parses the classic libpcap format, Ethernet / Linux-cooked framing,
IPv4 and TCP/UDP headers, and the Modbus MBAP header directly with ``struct``.

Every IPv4 TCP/UDP packet becomes one record. Modbus fields are filled in only
for TCP payloads on port 502; otherwise they are -1.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import struct
import sys
from dataclasses import dataclass, fields
from pathlib import Path
from typing import BinaryIO, Iterator

MODBUS_PORT = 502

_PCAP_MAGIC = {
    b"\xd4\xc3\xb2\xa1": ("<", 1e-6),
    b"\xa1\xb2\xc3\xd4": (">", 1e-6),
    b"\x4d\x3c\xb2\xa1": ("<", 1e-9),
    b"\xa1\xb2\x3c\x4d": (">", 1e-9),
}
LINKTYPE_ETHERNET = 1
LINKTYPE_LINUX_SLL = 113

# Function codes whose request body starts with (address, quantity/value).
_ADDR_QTY_FCS = {1, 2, 3, 4, 5, 6, 15, 16}


@dataclass(slots=True)
class PacketRecord:
    ts: float
    src_ip: str
    dst_ip: str
    proto: int  # 6 = TCP, 17 = UDP
    sport: int
    dport: int
    ip_len: int
    ttl: int
    tcp_flags: int
    tcp_window: int
    payload_len: int
    is_modbus: int
    is_request: int  # 1 if sent to port 502, 0 if sent from it, -1 otherwise
    mb_tid: int = -1
    mb_pid: int = -1
    mb_len: int = -1
    mb_unit: int = -1
    mb_fc: int = -1
    mb_exception: int = -1
    mb_addr: int = -1
    mb_qty: int = -1
    mb_frames: int = -1  # number of MBAP frames found in this TCP payload
    mb_len_mismatch: int = -1  # 1 if MBAP length fields disagree with the bytes present


COLUMNS = [f.name for f in fields(PacketRecord)]


def _open(path: Path) -> BinaryIO:
    return gzip.open(path, "rb") if path.suffix == ".gz" else open(path, "rb")


def _ip(b: bytes) -> str:
    return f"{b[0]}.{b[1]}.{b[2]}.{b[3]}"


def parse_modbus(payload: bytes) -> dict[str, int]:
    """Decode the first MBAP frame and count stacked frames in a TCP payload."""
    out = {"mb_frames": 0, "mb_len_mismatch": 0}
    offset = 0
    first = True
    while len(payload) - offset >= 7:
        tid, pid, length, unit = struct.unpack_from(">HHHB", payload, offset)
        frame_end = offset + 6 + length
        if first:
            out.update(mb_tid=tid, mb_pid=pid, mb_len=length, mb_unit=unit)
            if len(payload) - offset >= 8:
                fc = payload[offset + 7]
                out["mb_fc"] = fc & 0x7F
                out["mb_exception"] = 1 if fc & 0x80 else 0
                if (fc & 0x7F) in _ADDR_QTY_FCS and len(payload) - offset >= 12:
                    out["mb_addr"], out["mb_qty"] = struct.unpack_from(
                        ">HH", payload, offset + 8
                    )
            first = False
        out["mb_frames"] += 1
        if length < 2 or frame_end > len(payload):
            out["mb_len_mismatch"] = 1
            break
        offset = frame_end
    if offset != len(payload) and out["mb_frames"]:
        out["mb_len_mismatch"] = 1
    return out


def iter_packets(path: str | Path) -> Iterator[PacketRecord]:
    """Yield one PacketRecord per IPv4 TCP/UDP packet in a .pcap or .pcap.gz file."""
    path = Path(path)
    with _open(path) as fh:
        header = fh.read(24)
        if len(header) < 24 or header[:4] not in _PCAP_MAGIC:
            raise ValueError(f"Not a classic libpcap file (pcapng unsupported): {path}")
        endian, tick = _PCAP_MAGIC[header[:4]]
        linktype = struct.unpack(endian + "I", header[20:24])[0]
        if linktype == LINKTYPE_ETHERNET:
            l2_len, ethertype_at = 14, 12
        elif linktype == LINKTYPE_LINUX_SLL:
            l2_len, ethertype_at = 16, 14
        else:
            raise ValueError(f"Unsupported link type {linktype} in {path}")
        rec_hdr = struct.Struct(endian + "IIII")

        while True:
            hdr = fh.read(16)
            if len(hdr) < 16:
                return
            sec, frac, incl, _orig = rec_hdr.unpack(hdr)
            data = fh.read(incl)
            if len(data) < incl:
                return  # truncated final record
            if len(data) < l2_len + 20:
                continue
            ethertype = struct.unpack_from(">H", data, ethertype_at)[0]
            l3 = l2_len
            if ethertype == 0x8100:  # one VLAN tag
                ethertype = struct.unpack_from(">H", data, l3 + 2)[0]
                l3 += 4
            if ethertype != 0x0800 or len(data) < l3 + 20:
                continue
            ihl = (data[l3] & 0x0F) * 4
            ip_len = struct.unpack_from(">H", data, l3 + 2)[0]
            ttl, proto = data[l3 + 8], data[l3 + 9]
            src, dst = _ip(data[l3 + 12 : l3 + 16]), _ip(data[l3 + 16 : l3 + 20])
            l4 = l3 + ihl
            ip_end = min(len(data), l3 + ip_len) if ip_len else len(data)
            ts = sec + frac * tick

            if proto == 6 and len(data) >= l4 + 20:
                sport, dport, _seq, _ack, off_flags, window = struct.unpack_from(
                    ">HHIIHH", data, l4
                )
                thl = (off_flags >> 12) * 4
                flags = off_flags & 0x1FF
                payload = data[l4 + thl : ip_end]
            elif proto == 17 and len(data) >= l4 + 8:
                sport, dport = struct.unpack_from(">HH", data, l4)
                flags = window = -1
                payload = data[l4 + 8 : ip_end]
            else:
                continue

            is_mb = proto == 6 and MODBUS_PORT in (sport, dport) and len(payload) >= 7
            rec = PacketRecord(
                ts=ts,
                src_ip=src,
                dst_ip=dst,
                proto=proto,
                sport=sport,
                dport=dport,
                ip_len=ip_len,
                ttl=ttl,
                tcp_flags=flags,
                tcp_window=window,
                payload_len=len(payload),
                is_modbus=int(is_mb),
                is_request=1 if dport == MODBUS_PORT else 0 if sport == MODBUS_PORT else -1,
            )
            if is_mb:
                for key, value in parse_modbus(payload).items():
                    setattr(rec, key, value)
            yield rec


def extract_to_csv(pcap: Path, out_csv: Path, limit: int | None = None) -> int:
    """Write packet records of ``pcap`` to a (optionally .gz) CSV; return row count."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if out_csv.suffix == ".gz" else open
    n = 0
    with opener(out_csv, "wt", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(COLUMNS)
        for rec in iter_packets(pcap):
            writer.writerow([getattr(rec, c) for c in COLUMNS])
            n += 1
            if limit and n >= limit:
                break
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pcap", type=Path)
    parser.add_argument("out_csv", type=Path, help="Output .csv or .csv.gz")
    parser.add_argument("--limit", type=int, default=None, help="Stop after N packets")
    args = parser.parse_args()
    n = extract_to_csv(args.pcap, args.out_csv, args.limit)
    print(f"wrote {n} packets to {args.out_csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
