import gzip
import struct

import pytest

from nids.pcap_modbus import iter_packets, parse_modbus


def _mbap(tid, unit, pdu, length=None):
    return struct.pack(">HHHB", tid, 0, len(pdu) + 1 if length is None else length, unit) + pdu


def _packet(src, dst, sport, dport, payload):
    tcp = struct.pack(">HHIIHHHH", sport, dport, 1, 1, (5 << 12) | 0x18, 512, 0, 0)
    ip = struct.pack(">BBHHHBBH4s4s", 0x45, 0, 20 + len(tcp) + len(payload), 0, 0, 64, 6, 0,
                     bytes(src), bytes(dst))
    eth = b"\x00" * 12 + b"\x08\x00"
    return eth + ip + tcp + payload


def _write_pcap(path, frames):
    out = struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
    for ts, frame in frames:
        out += struct.pack("<IIII", int(ts), int(round((ts % 1) * 1e6)), len(frame), len(frame)) + frame
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wb") as fh:
        fh.write(out)


def test_parse_modbus_read_request():
    out = parse_modbus(_mbap(7, 1, bytes([3]) + struct.pack(">HH", 100, 10)))
    assert out == {"mb_frames": 1, "mb_len_mismatch": 0, "mb_tid": 7, "mb_pid": 0, "mb_len": 6,
                   "mb_unit": 1, "mb_fc": 3, "mb_exception": 0, "mb_addr": 100, "mb_qty": 10}


def test_parse_modbus_counts_stacked_frames_and_length_mismatch():
    one = _mbap(1, 1, bytes([5]) + struct.pack(">HH", 13, 0xFF00))
    assert parse_modbus(one + one + one)["mb_frames"] == 3
    bad = _mbap(1, 1, bytes([3]) + struct.pack(">HH", 0, 1), length=200)
    assert parse_modbus(bad)["mb_len_mismatch"] == 1
    exc = parse_modbus(_mbap(2, 1, bytes([0x83, 2])))
    assert (exc["mb_fc"], exc["mb_exception"]) == (3, 1)


@pytest.mark.parametrize("name", ["cap.pcap", "cap.pcap.gz"])
def test_iter_packets_reads_modbus_and_other_tcp(tmp_path, name):
    req = _mbap(42, 1, bytes([1]) + struct.pack(">HH", 0, 8))
    path = tmp_path / name
    _write_pcap(path, [
        (1678846865.25, _packet([185, 175, 0, 3], [185, 175, 0, 4], 40000, 502, req)),
        (1678846866.0, _packet([185, 175, 0, 6], [185, 175, 0, 2], 5000, 1099, b"rmi")),
    ])
    recs = list(iter_packets(path))
    assert len(recs) == 2
    a, b = recs
    assert (a.src_ip, a.dst_ip, a.is_modbus, a.is_request) == ("185.175.0.3", "185.175.0.4", 1, 1)
    assert (a.mb_tid, a.mb_fc, a.mb_addr, a.mb_qty) == (42, 1, 0, 8)
    assert a.ts == pytest.approx(1678846865.25)
    assert (b.is_modbus, b.is_request, b.mb_fc, b.payload_len) == (0, -1, -1, 3)


def test_iter_packets_rejects_non_pcap(tmp_path):
    path = tmp_path / "x.pcap"
    path.write_bytes(b"\x0a\x0d\x0d\x0a" + b"\x00" * 40)  # pcapng magic
    with pytest.raises(ValueError, match="pcapng unsupported"):
        list(iter_packets(path))
