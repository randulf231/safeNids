import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from nids.features import FEATURES
from nids.labeling import CLASSES
from nids.model import MLPDetector, save


@pytest.fixture()
def client(tmp_path, monkeypatch):
    lab = tmp_path / "data" / "processed" / "modbus"
    lab.mkdir(parents=True)
    (lab / "summary.json").write_text(json.dumps({
        "windows": 3, "log_rows_dropped_bad_timestamp": 1,
        "captures": [
            {"capture": "a", "scenario": "benign", "labels": {"benign": 10}},
            {"capture": "b", "scenario": "compromised-scada", "labels": {"benign": 5, "recon": 2}},
        ],
    }))
    feats = tmp_path / "data" / "processed" / "features"
    feats.mkdir(parents=True)
    (feats / "summary.json").write_text(json.dumps({"counts": {"recon": {"test": 2}}, "rows": 17,
                                                     "features": FEATURES, "excluded_days": []}))
    n = len(FEATURES)
    np.savez(feats / "test.npz", X=np.random.default_rng(0).normal(size=(4, n)).astype(np.float32),
             y=np.array([0, 0, 1, 1]), scenario=np.array(["benign"] * 4), ts=np.arange(4.0))
    run = tmp_path / "experiments" / "runs" / "r1"
    run.mkdir(parents=True)
    save(MLPDetector(np.zeros(n), np.ones(n), len(CLASSES), hidden=(8,)), run / "model.pt")
    metrics = {
        "test": {"accuracy": 0.9, "macro_f1": 0.8,
                 "detection": {"precision": 1, "recall": 1, "f1": 1, "false_positive_rate": 0},
                 "per_class": {"benign": {"precision": 1, "recall": 1, "f1-score": 1, "support": 2}},
                 "confusion_matrix": {"labels": ["benign"], "matrix": [[2]]}},
        "cost": {"params": 1}, "history": [{"epoch": 1, "val_macro_f1": 0.5}], "config": {"seed": 0},
    }
    (run / "metrics.json").write_text(json.dumps(metrics))
    (run / "attacks.json").write_text(json.dumps({
        "run": "r1", "clean_detection_recall": 0.99, "epsilons": [1.0, 2.0],
        "attacks": {"pgd": [{"epsilon": 1.0, "evasion_rate": 0.02, "budget": {"l2_mean": 1.0},
                             "per_family": {"recon": {"n": 2, "evasion_rate": 0.0}}}]},
    }))
    monkeypatch.setenv("NIDS_ROOT", str(tmp_path))

    from nids import api
    api._model.cache_clear()
    api._test_set.cache_clear()
    return TestClient(api.app)


def test_health_and_data(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["runs"] == ["r1"]
    d = client.get("/api/data").json()
    assert (d["captures"], d["messages"], d["attack_messages"]) == (2, 17, 2)
    assert d["by_label"][0] == {"label": "benign", "packets": 15}
    assert {s["scenario"]: s["attack"] for s in d["by_scenario"]} == {"benign": 0, "compromised-scada": 2}


def test_runs_and_metrics(client):
    assert client.get("/api/runs").json()[0]["name"] == "r1"
    m = client.get("/api/runs/r1").json()
    assert m["per_class"][0]["label"] == "benign" and m["confusion"]["matrix"] == [[2]]
    assert client.get("/api/runs/nope").status_code == 404


def test_sample_and_classify(client):
    s = client.get("/api/sample", params={"run": "r1", "label": "recon", "seed": 3}).json()
    assert s["true_label"] == "recon" and s["pool_size"] == 2
    assert abs(sum(p["p"] for p in s["probabilities"]) - 1) < 1e-5
    assert s["predicted"] in CLASSES
    c = client.post("/api/classify", params={"run": "r1"}, json={"features": s["features"]}).json()
    assert c["predicted"] == s["predicted"]
    bad = client.post("/api/classify", params={"run": "r1"}, json={"features": {"x": 1}})
    assert bad.status_code == 400
    assert client.get("/api/sample", params={"run": "r1", "label": "nope"}).status_code == 400


def test_defense_summary(client, tmp_path):
    from nids import api

    assert client.get("/api/defense").status_code == 404
    api._paths()["defense"].write_text(json.dumps({"epsilons": [1.0], "defenses": {"adv": {"runs": ["adv_seed0"]}}}))
    d = client.get("/api/defense").json()
    assert d["defenses"]["adv"]["runs"] == ["adv_seed0"]


def test_attacks_and_meta(client):
    a = client.get("/api/attacks/r1").json()
    assert a["clean_detection_recall"] == 0.99
    assert a["attacks"]["pgd"][0]["evasion_rate"] == 0.02
    assert client.get("/api/attacks/nope").status_code == 404
    m = client.get("/api/meta").json()
    names = [f["feature"] for f in m["mutable_features"]]
    assert "payload_len" in names and "log_dt_prev" in names
    assert all(set(f) == {"feature", "move"} for f in m["mutable_features"])


def _png_bytes(size=(40, 30)) -> bytes:
    from io import BytesIO

    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", size, (0, 103, 227)).save(buf, "PNG")
    return buf.getvalue()


def test_team_photo_upload_and_read(client):
    t = client.get("/api/team").json()
    assert [m["id"] for m in t["members"]] == ["opoola", "yancy"]
    assert t["can_edit"] is True and t["members"][0]["photo_version"] is None
    assert client.get("/api/team/opoola/photo").status_code == 404

    r = client.post("/api/team/opoola/photo", content=_png_bytes(), headers={"Content-Type": "image/png"})
    assert r.status_code == 200
    photo = client.get("/api/team/opoola/photo")
    assert photo.status_code == 200 and photo.headers["content-type"] == "image/jpeg"

    from io import BytesIO

    from PIL import Image
    assert Image.open(BytesIO(photo.content)).size == (512, 512)  # re-encoded square JPEG
    assert client.get("/api/team").json()["members"][0]["photo_version"] is not None


def test_team_photo_rejects_bad_input(client):
    assert client.post("/api/team/opoola/photo", content=b"not an image").status_code == 415
    assert client.post("/api/team/opoola/photo", content=b"").status_code == 400
    assert client.post("/api/team/nobody/photo", content=_png_bytes()).status_code == 404


def test_team_photo_upload_is_local_only(client):
    from nids import api

    remote = TestClient(api.app, client=("203.0.113.9", 50000))
    assert remote.get("/api/team").json()["can_edit"] is False
    assert remote.post("/api/team/opoola/photo", content=_png_bytes()).status_code == 403
