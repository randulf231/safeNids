"""Export every API response the web app needs as static JSON, for hosting without the Python backend.

    python -m nids.export_static web/public/api-static --samples 16

Each GET endpoint is called through FastAPI's test client and written to a file whose path mirrors the
URL (``/api/runs/x`` -> ``runs/x.json``). ``/api/sample`` is random, so for every run and class it writes a
list of real test packets already classified by that run's model (seeds 0..n-1); the web app picks from
that list. Team photos saved locally are copied in; uploads are switched off.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from nids.api import app


def _write(out: Path, rel: str, obj) -> None:
    p = out / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, separators=(",", ":")))


def _round(obj, nd: int = 6):
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, dict):
        return {k: _round(v, nd) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v, nd) for v in obj]
    return obj


def export(out: Path, n_samples: int) -> dict:
    if out.exists():
        shutil.rmtree(out)
    c = TestClient(app)

    def get(url: str):
        r = c.get(url)
        r.raise_for_status()
        return _round(r.json())

    for name in ("health", "data", "runs", "defense", "meta"):
        _write(out, f"{name}.json", get(f"/api/{name}"))
    # Photos saved through the local app (data/team/<id>.jpg) are published as static files.
    team = get("/api/team")
    team["can_edit"] = False
    for m in team["members"]:
        photo = Path(__file__).resolve().parents[2] / "data" / "team" / f"{m['id']}.jpg"
        if m["photo_version"] and photo.exists():
            (out / "team").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(photo, out / "team" / f"{m['id']}.jpg")
        else:
            m["photo_version"] = None
    _write(out, "team.json", team)

    meta = get("/api/meta")
    counts = {"runs": 0, "attacks": 0, "samples": 0}
    for run in get("/api/runs"):
        name = run["name"]
        _write(out, f"runs/{name}.json", get(f"/api/runs/{name}"))
        counts["runs"] += 1
        r = c.get(f"/api/attacks/{name}")
        if r.status_code == 200:
            _write(out, f"attacks/{name}.json", _round(r.json()))
            counts["attacks"] += 1
        for label in meta["classes"]:
            rows = []
            for seed in range(n_samples):
                r = c.get("/api/sample", params={"run": name, "label": label, "seed": seed})
                if r.status_code != 200:
                    break
                rows.append(_round(r.json()))
            if rows:
                _write(out, f"samples/{name}/{label}.json", rows)
                counts["samples"] += len(rows)
    return counts


def main() -> None:
    p = argparse.ArgumentParser(description="Export API responses as static JSON for the web app.")
    p.add_argument("out", type=Path)
    p.add_argument("--samples", type=int, default=16, help="classified test packets per run and class")
    a = p.parse_args()
    print(export(a.out, a.samples))


if __name__ == "__main__":
    main()
