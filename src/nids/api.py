"""HTTP API for the NIDS web app (FastAPI).

Run from the repository root:

    $env:PYTHONPATH = ".\\src"
    python -m uvicorn nids.api:app --port 8000 --reload

Every response is read from files the pipeline wrote; nothing is simulated.
Paths can be redirected with the NIDS_ROOT environment variable (tests use it).
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from nids.features import FEATURES
from nids.labeling import BENIGN, CLASSES

BENIGN_ID = CLASSES.index(BENIGN)


def root() -> Path:
    return Path(os.environ.get("NIDS_ROOT", Path(__file__).resolve().parents[2]))


def _paths() -> dict[str, Path]:
    r = root()
    return {
        "labeled": r / "data" / "processed" / "modbus" / "summary.json",
        "features": r / "data" / "processed" / "features",
        "runs": r / "experiments" / "runs",
        "defense": r / "experiments" / "defense_summary.json",
    }


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


app = FastAPI(title="Smart-Grid NIDS API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------- cached loaders ----------
@lru_cache(maxsize=4)
def _model(run: str):
    from nids.model import load

    path = _paths()["runs"] / run / "model.pt"
    if not path.exists():
        raise HTTPException(404, f"Run {run!r} has no model.pt")
    return load(path)[0]


@lru_cache(maxsize=1)
def _test_set() -> dict:
    path = _paths()["features"] / "test.npz"
    if not path.exists():
        raise HTTPException(404, "Test features not built yet (python -m nids.features ...)")
    d = np.load(path, allow_pickle=False)
    return {"X": d["X"], "y": d["y"], "scenario": d["scenario"], "ts": d["ts"]}


def _runs() -> list[str]:
    return sorted(p.parent.name for p in _paths()["runs"].glob("*/metrics.json"))


def _classify(run: str, x: np.ndarray) -> dict:
    with torch.no_grad():
        prob = torch.softmax(_model(run)(torch.from_numpy(x[None, :].astype(np.float32))), 1).numpy()[0]
    pred = int(prob.argmax())
    order = np.argsort(prob)[::-1]
    return {
        "predicted": CLASSES[pred],
        "is_attack": pred != BENIGN_ID,
        "confidence": float(prob[pred]),
        "probabilities": [{"label": CLASSES[i], "p": float(prob[i])} for i in order],
    }


# ---------- endpoints ----------
@app.get("/api/health")
def health() -> dict:
    p = _paths()
    return {
        "status": "ok",
        "labeled_data": p["labeled"].exists(),
        "features": (p["features"] / "summary.json").exists(),
        "runs": _runs(),
    }


@app.get("/api/data")
def data_summary() -> dict:
    p = _paths()
    s = _read_json(p["labeled"])
    if s is None:
        raise HTTPException(404, "Labeled data not built yet (python -m nids.build_dataset ...)")
    per_label: dict[str, int] = {}
    per_scenario: dict[str, dict[str, int]] = {}
    for c in s["captures"]:
        sc = per_scenario.setdefault(c["scenario"], {"benign": 0, "attack": 0, "captures": 0})
        sc["captures"] += 1
        for label, n in c["labels"].items():
            per_label[label] = per_label.get(label, 0) + n
            sc["benign" if label == BENIGN else "attack"] += n
    feats = _read_json(p["features"] / "summary.json") or {}
    return {
        "captures": len(s["captures"]),
        "messages": sum(per_label.values()),
        "attack_messages": sum(v for k, v in per_label.items() if k != BENIGN),
        "attack_windows": s["windows"],
        "log_rows_dropped": s["log_rows_dropped_bad_timestamp"],
        "by_label": [{"label": k, "packets": v} for k, v in sorted(per_label.items(), key=lambda kv: -kv[1])],
        "by_scenario": [{"scenario": k, **v} for k, v in sorted(per_scenario.items())],
        "split": {
            "counts": feats.get("counts"),
            "rows": feats.get("rows"),
            "excluded_days": feats.get("excluded_days", []),
            "features": feats.get("features", []),
        },
    }


@app.get("/api/runs")
def runs() -> list[dict]:
    out = []
    for name in _runs():
        m = _read_json(_paths()["runs"] / name / "metrics.json")
        out.append({"name": name, "detection_f1": m["test"]["detection"]["f1"],
                    "macro_f1": m["test"]["macro_f1"], "seed": m.get("config", {}).get("seed")})
    return out


@app.get("/api/runs/{run}")
def run_metrics(run: str) -> dict:
    if run not in _runs():
        raise HTTPException(404, f"Unknown run {run!r}")
    m = _read_json(_paths()["runs"] / run / "metrics.json")
    t = m["test"]
    labels = t["confusion_matrix"]["labels"]
    return {
        "name": run,
        "detection": t["detection"],
        "accuracy": t["accuracy"],
        "macro_f1": t["macro_f1"],
        "per_class": [{"label": k, "precision": t["per_class"][k]["precision"],
                       "recall": t["per_class"][k]["recall"], "f1": t["per_class"][k]["f1-score"],
                       "support": int(t["per_class"][k]["support"])} for k in labels],
        "confusion": t["confusion_matrix"],
        "cost": m["cost"],
        "history": m["history"],
        "train_class_counts": m.get("train_class_counts", {}),
    }


@app.get("/api/sample")
def sample(run: str = Query(...), label: str = Query(...), seed: int = Query(0, ge=0)) -> dict:
    """Pick a real test packet of the given true class and classify it."""
    if label not in CLASSES:
        raise HTTPException(400, f"Unknown class {label!r}")
    if run not in _runs():
        raise HTTPException(404, f"Unknown run {run!r}")
    d = _test_set()
    pool = np.flatnonzero(d["y"] == CLASSES.index(label))
    if not len(pool):
        raise HTTPException(404, f"No test packets of class {label!r}")
    i = int(pool[np.random.default_rng(seed).integers(len(pool))])
    x = d["X"][i]
    return {
        "index": i,
        "true_label": label,
        "scenario": str(d["scenario"][i]),
        "timestamp": float(d["ts"][i]),
        "pool_size": int(len(pool)),
        "features": {f: float(v) for f, v in zip(FEATURES, x)},
        **_classify(run, x),
    }


class FeatureVector(BaseModel):
    features: dict[str, float]


@app.post("/api/classify")
def classify(body: FeatureVector, run: str = Query(...)) -> dict:
    """Classify a feature vector given by name (used later by the Attack Lab)."""
    if run not in _runs():
        raise HTTPException(404, f"Unknown run {run!r}")
    missing = [f for f in FEATURES if f not in body.features]
    if missing:
        raise HTTPException(400, f"Missing features: {missing}")
    return _classify(run, np.array([body.features[f] for f in FEATURES], dtype=np.float32))


@app.get("/api/attacks/{run}")
def attacks(run: str) -> dict:
    """Protocol-constrained adversarial attack results for a run (run_attacks wrote them)."""
    if run not in _runs():
        raise HTTPException(404, f"Unknown run {run!r}")
    a = _read_json(_paths()["runs"] / run / "attacks.json")
    if a is None:
        raise HTTPException(404, f"Run {run!r} has no attacks.json (python -m nids.run_attacks ...)")
    return a


@app.get("/api/defense")
def defense() -> dict:
    """No defense vs. noise injection vs. adversarial training, mean +/- std over seeds."""
    s = _read_json(_paths()["defense"])
    if s is None:
        raise HTTPException(404, "Defense results not built yet (python -m nids.grid ..., then nids.summarize)")
    return s


@app.get("/api/meta")
def meta() -> dict:
    from nids.attack import mutable_spec

    direction = {1: "increase", -1: "decrease", 0: "either"}
    mutable = [{"feature": f, "move": direction[d]} for f, d in mutable_spec().items()]
    return {"classes": CLASSES, "benign": BENIGN, "features": FEATURES, "mutable_features": mutable}


# ---------- team photos ----------
# The team comes from the course guidelines. Photos are stored under data/team/ (git-ignored).
# Only the machine running the API may change them: anyone else can view, not upload.
TEAM = {
    "opoola": "Matthew Oluwabusayo Opoola",
    "yancy": "Randulf Koko Yancy Jr",
}
PHOTO_MAX_BYTES = 5 * 1024 * 1024
PHOTO_SIZE = 512
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


def _team_dir() -> Path:
    return root() / "data" / "team"


def _photo_path(member: str) -> Path:
    if member not in TEAM:
        raise HTTPException(404, f"Unknown team member {member!r}")
    return _team_dir() / f"{member}.jpg"


def _is_local(request: Request) -> bool:
    return bool(request.client) and request.client.host in LOCAL_HOSTS


@app.get("/api/team")
def team(request: Request) -> dict:
    members = []
    for key, name in TEAM.items():
        p = _team_dir() / f"{key}.jpg"
        members.append({"id": key, "name": name,
                        "photo_version": int(p.stat().st_mtime) if p.exists() else None})
    return {"members": members, "can_edit": _is_local(request)}


@app.get("/api/team/{member}/photo")
def team_photo(member: str) -> FileResponse:
    p = _photo_path(member)
    if not p.exists():
        raise HTTPException(404, "No photo uploaded yet")
    return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})


@app.post("/api/team/{member}/photo")
async def upload_team_photo(member: str, request: Request) -> dict:
    """Store a member's photo. Body: the raw image bytes (PNG, JPEG or WebP).

    The image is decoded and re-encoded as a square JPEG, which drops metadata and anything
    that is not pixels.
    """
    if not _is_local(request):
        raise HTTPException(403, "Photos can only be changed on the computer running SafeNIDS")
    path = _photo_path(member)
    body = await request.body()
    if not body:
        raise HTTPException(400, "Empty upload")
    if len(body) > PHOTO_MAX_BYTES:
        raise HTTPException(413, "Photo is larger than 5 MB")

    from io import BytesIO

    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        img = Image.open(BytesIO(body))
        if img.format not in {"PNG", "JPEG", "WEBP"}:
            raise HTTPException(415, "Use a PNG, JPG or WebP image")
        img.load()
    except UnidentifiedImageError:
        raise HTTPException(415, "That file is not an image") from None
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = ImageOps.fit(img, (PHOTO_SIZE, PHOTO_SIZE), Image.LANCZOS, centering=(0.5, 0.4))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "JPEG", quality=88)
    return {"id": member, "photo_version": int(path.stat().st_mtime)}
