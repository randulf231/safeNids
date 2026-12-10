"""The Scapy rebuild must produce valid Modbus/TCP with the requested padding and TID."""

from __future__ import annotations

import struct

import numpy as np
import pytest

pytest.importorskip("scapy")

from scapy.all import load_contrib  # noqa: E402
from scapy.layers.inet import IP, TCP  # noqa: E402
from scapy.layers.l2 import Ether  # noqa: E402
from scapy.packet import Raw  # noqa: E402

from nids.features import FEATURES  # noqa: E402
from nids.pcap_modbus import LINKTYPE_ETHERNET, parse_modbus  # noqa: E402
from nids.scapy_check import checksums_valid, rebuild, tcp_payload, verify, write_pcap  # noqa: E402
from nids.sender_split import attacker_sent  # noqa: E402

load_contrib("modbus")
IDX = {n: i for i, n in enumerate(FEATURES)}
ETH = LINKTYPE_ETHERNET


def _read_holding_request(tid: int = 7) -> bytes:
    # MBAP: tid, pid 0, length 6, unit 1; PDU: fc 3, addr 10, qty 2
    adu = struct.pack(">HHHB", tid, 0, 6, 1) + struct.pack(">BHH", 3, 10, 2)
    pkt = (Ether(dst="02:00:00:00:00:01", src="02:00:00:00:00:02")
           / IP(src="185.175.0.7", dst="185.175.0.4") / TCP(sport=40000, dport=502, flags="PA") / Raw(adu))
    return bytes(pkt)


def _features_for(frame: bytes) -> np.ndarray:
    x = np.zeros(len(FEATURES))
    payload = tcp_payload(frame, ETH)
    x[IDX["ip_len"]] = struct.unpack_from(">H", frame, 14 + 2)[0]
    x[IDX["payload_len"]] = len(payload)
    x[IDX["mb_len"]] = parse_modbus(payload)["mb_len"]
    return x


def test_original_frame_is_valid():
    frame = _read_holding_request()
    assert checksums_valid(frame, ETH) == (True, True)


def test_padding_keeps_valid_modbus_and_matches_features():
    frame = _read_holding_request()
    adv = rebuild(frame, ETH, pad=20, new_tid=None)
    x_adv = _features_for(frame)
    for name in ("ip_len", "payload_len", "mb_len"):
        x_adv[IDX[name]] += 20
    checks = verify(frame, adv, ETH, x_adv)
    assert all(checks.values()), checks
    assert tcp_payload(adv, ETH).endswith(b"\x00" * 20)


def test_corrupted_checksum_is_caught():
    adv = bytearray(rebuild(_read_holding_request(), ETH, pad=4, new_tid=None))
    adv[-1] ^= 0xFF  # flip a payload byte without fixing the TCP checksum
    assert checksums_valid(bytes(adv), ETH) == (True, False)


def test_tid_is_set():
    adv = rebuild(_read_holding_request(tid=7), ETH, pad=0, new_tid=1234)
    payload = tcp_payload(adv, ETH)
    assert struct.unpack_from(">H", payload, 0)[0] == 1234
    assert parse_modbus(payload)["mb_len_mismatch"] == 0
    assert checksums_valid(adv, ETH) == (True, True)


def test_write_pcap_round_trip(tmp_path):
    from nids.pcap_modbus import iter_packets

    adv = rebuild(_read_holding_request(), ETH, pad=8, new_tid=None)
    path = tmp_path / "adv.pcap"
    write_pcap(path, ETH, [(1_700_000_000.25, adv)])
    rec = next(iter(iter_packets(path)))
    assert rec.payload_len == 12 + 8 and rec.mb_len == 6 + 8 and rec.mb_len_mismatch == 0


def test_attacker_sent_by_scenario():
    X = np.zeros((4, len(FEATURES)))
    X[[0, 2], IDX["is_request"]] = 1
    scen = np.array(["external", "external", "compromised-ied", "compromised-ied"])
    assert attacker_sent(X, scen).tolist() == [True, False, False, True]
