import pandas as pd
import pytest

from nids.labeling import (
    attack_family,
    build_windows,
    label_packets,
    load_attack_logs,
    scenario_of,
)


@pytest.mark.parametrize(
    "text, family",
    [
        ("Brute force or specific coil. Address: 13", "brute_force_write"),
        ("Brute force or specific - Complete", "brute_force_write"),
        ("Starting Query flooding.. ", "query_flooding"),
        ("Stacked Modbus Frames", "frame_stacking"),
        ("Starting Frame Stacking... ", "frame_stacking"),
        ("Delay Response Attack: Delaying response by 7481 milliseconds", "delay_response"),
        ("Baseline Replay: In position", "replay"),
        ("Recon. Range: 65535", "recon"),
        ("False Data Injection Attack", "false_data_injection"),
        ("something else", None),
    ],
)
def test_attack_family(text, family):
    assert attack_family(text) == family


def _write_logs(root):
    scada = root / "Modbus Dataset" / "attack" / "compromised-scada" / "attack logs" / "d"
    scada.mkdir(parents=True)
    (scada / "a.csv").write_text(
        "Timestamp,TargetIP,Attack,TransactionID\n"
        "2023-03-15 00:00:10.000,185.175.0.4,Brute force or specific coil. Address: 1,5\n"
        "2023-03-15 00:00:10.100,185.175.0.4,Brute force or specific - Complete,65535\n"
        "2023-03-15 00:01:00.000,185.175.0.4,Query Flooding,9\n"
    )
    (scada / "bad-original.csv").write_text(
        "Timestamp,TargetIP,Attack,TransactionID\n07:40.5,185.175.0.4,Replay,1\n"
    )
    ext = root / "Modbus Dataset" / "attack" / "external" / "external-attacker" / "attacker logs" / "d"
    ext.mkdir(parents=True)
    (ext / "e.csv").write_text("Timestamp,Attack\n2023-01-01 00:00:00.000,Recon. Range: 65535\n")


def test_load_logs_and_build_windows(tmp_path):
    _write_logs(tmp_path)
    events, dropped = load_attack_logs(tmp_path)
    assert dropped == 1
    assert len(events) == 4
    windows = build_windows(events, default_duration=2.0)
    scada = windows[windows.scenario == "compromised-scada"].sort_values("start")
    assert scada.family.tolist() == ["brute_force_write", "query_flooding"]
    assert scada.end.iloc[0] - scada.start.iloc[0] == pytest.approx(0.1)
    assert bool(scada.paired.iloc[0]) and not bool(scada.paired.iloc[1])
    assert scada.end.iloc[1] - scada.start.iloc[1] == pytest.approx(2.0)


def _packets(rows):
    cols = ["ts", "src_ip", "dst_ip", "is_modbus", "is_request"]
    return pd.DataFrame(rows, columns=cols)


def test_label_packets_by_window_target_and_direction(tmp_path):
    _write_logs(tmp_path)
    events, _ = load_attack_logs(tmp_path)
    windows = build_windows(events, default_duration=2.0)
    t0 = pd.Timestamp("2023-03-15 00:00:10").timestamp()
    pk = _packets([
        (t0 + 0.05, "185.175.0.3", "185.175.0.4", 1, 1),   # request to target, in window
        (t0 + 0.06, "185.175.0.4", "185.175.0.3", 1, 0),   # response from target
        (t0 + 0.05, "185.175.0.3", "185.175.0.8", 1, 1),   # other target
        (t0 + 0.05, "185.175.0.3", "185.175.0.4", 0, -1),  # not Modbus
        (t0 + 30.0, "185.175.0.3", "185.175.0.4", 1, 1),   # outside any window
        (t0 + 51.0, "185.175.0.3", "185.175.0.4", 1, 1),   # unpaired flood start + default
    ])
    labels = label_packets(pk, "compromised-scada", windows, events, tolerance=0.0)
    assert labels.tolist() == ["brute_force_write", "brute_force_write", "benign", "benign",
                               "benign", "query_flooding"]
    assert set(label_packets(pk, "benign")) == {"benign"}


def test_label_packets_external_uses_attacker_ip(tmp_path):
    _write_logs(tmp_path)
    events, _ = load_attack_logs(tmp_path)
    t0 = pd.Timestamp("2023-01-01 00:00:00").timestamp()
    pk = _packets([
        (t0 + 1, "185.175.0.7", "185.175.0.4", 1, 1),
        (t0 + 1, "185.175.0.3", "185.175.0.4", 1, 1),
        (t0 - 100, "185.175.0.4", "185.175.0.7", 0, -1),
    ])
    labels = label_packets(pk, "external", events=events)
    assert labels.tolist() == ["recon", "benign", "external_unattributed"]


def test_label_packets_compromised_ied_marks_poisoned_responses(tmp_path):
    ied = tmp_path / "Modbus Dataset" / "attack" / "compromised-ied" / "attack logs" / "d"
    ied.mkdir(parents=True)
    (ied / "i.csv").write_text(
        "Timestamp,TargetIP,Attack,TransactionID\n"
        "2023-03-24 00:24:42.000,185.175.0.2,Delay Response Attack: Delaying response by 7000 milliseconds,35612\n"
        "2023-03-24 00:24:49.000,185.175.0.2,Delay response: Sending response to client,35612\n"
    )
    events, _ = load_attack_logs(tmp_path)
    windows = build_windows(events)
    assert windows.tid.tolist() == [35612]
    t0 = pd.Timestamp("2023-03-24 00:24:42").timestamp()
    pk = pd.DataFrame(
        [
            (t0, "185.175.0.2", "185.175.0.5", 1, 1, 35612),        # HMI request: benign
            (t0 + 7.0, "185.175.0.5", "185.175.0.2", 1, 0, 35612),  # delayed poisoned reply
            (t0 + 7.0, "185.175.0.4", "185.175.0.2", 1, 0, 35612),  # other IED, same TID
            (t0 + 3.0, "185.175.0.5", "185.175.0.2", 1, 0, 35613),  # other TID
            (t0 + 60, "185.175.0.5", "185.175.0.2", 1, 0, 35612),   # outside window
        ],
        columns=["ts", "src_ip", "dst_ip", "is_modbus", "is_request", "mb_tid"],
    )
    labels = label_packets(pk, "compromised-ied", windows, events)
    assert labels.tolist() == ["benign", "delay_response", "benign", "benign", "benign"]


def test_unlabelable_days_and_drop_days(tmp_path):
    from nids.features import drop_days
    from nids.labeling import unlabelable_days

    logs = tmp_path / "Modbus Dataset" / "attack" / "compromised-scada" / "attack logs"
    (logs / "03-21-2023").mkdir(parents=True)
    (logs / "03-21-2023" / "x.csv").write_text("Timestamp,TargetIP,Attack,TransactionID\n07:40.5,a,Recon,0\n")
    (logs / "03-20-2023").mkdir()
    (logs / "03-20-2023" / "y.csv").write_text(
        "Timestamp,TargetIP,Attack,TransactionID\n2023-03-20 01:00:00.000,a,Recon,0\n"
    )
    days = unlabelable_days(tmp_path)
    assert days == [("compromised-scada", "2023-03-21")]
    ts = [pd.Timestamp(s).timestamp() for s in ("2023-03-20 23:59", "2023-03-21 00:01", "2023-03-21 12:00")]
    df = pd.DataFrame({"ts": ts, "scenario": ["compromised-scada", "compromised-scada", "external"]})
    assert drop_days(df, days).ts.tolist() == [ts[0], ts[2]]


def test_scenario_of():
    assert scenario_of("attack/compromised-ied/ied1a/x.pcap.gz") == "compromised-ied"
    assert scenario_of("benign/ied1a/x.pcap.gz") == "benign"
    with pytest.raises(ValueError):
        scenario_of("other/x.pcap.gz")
