import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.store import SystemStore


class FakePipeline:
    """Mirrors the TrafficPipeline control API without needing video."""

    def __init__(self, store):
        self.store = store
        self._settings = {
            "source": "sample.mp4",
            "model": "yolov8m.pt",
            "target_fps": 30,
            "detector": {"confidence": 0.3, "classes": [2, 3, 5, 7]},
            "ppm": {"reference_y_frac": 0.85, "lane_width_px": 180,
                    "lane_width_m": 3.5},
            "counting": {"line_y_frac": 0.55, "in_direction": "down"},
            "density": {"window": 15, "low_max": 8, "high_min": 18},
            "speed_limit_kmph": 60,
            "signals": {"green_a_s": 20, "green_b_s": 14, "yellow_s": 4,
                        "auto": True},
            "violations": {"overspeed": True, "wrong_way": True,
                           "red_light": True},
        }

    def get_settings(self):
        return dict(self._settings)

    def set_running(self, running):
        self.store.paused = not running
        return True, "running" if running else "stopped"

    def set_source(self, source):
        source = str(source).strip()
        if not source or len(source) > 500:
            return False, "source must be 1-500 characters"
        self._settings["source"] = source
        return True, f"source switched to {source}"

    def set_model(self, name):
        name = str(name).strip()
        if not name or len(name) > 200:
            return False, "model name must be 1-200 characters"
        self._settings["model"] = name
        return True, f"detection model set to {name}"

    def set_signal_mode(self, mode, A=None, B=None):
        if mode not in ("auto", "manual"):
            return False, "mode must be 'auto' or 'manual'"
        if mode == "manual":
            valid = ("GREEN", "YELLOW", "RED")
            if A not in valid or B not in valid:
                return False, "A and B must be GREEN, YELLOW or RED"
        return True, "ok"

    def apply_settings(self, updates):
        if not updates:
            return False, "no settings provided"
        if "speed_limit_kmph" in updates:
            v = updates["speed_limit_kmph"]
            if not isinstance(v, (int, float)) or not (1 <= v <= 300):
                return False, "speed_limit_kmph out of range [1.0, 300.0]"
        return True, "settings applied"

    def apply_calibration(self, updates):
        if not updates:
            return False, "no calibration values provided"
        return True, "calibration updated"


@pytest.fixture()
def env():
    store = SystemStore()
    app = create_app(store, FakePipeline(store))
    return TestClient(app), store


def test_health(env):
    client, _ = env
    assert client.get("/health").json() == {"status": "ok"}


def test_run_stop_and_continue(env):
    client, store = env
    assert client.post("/api/run", json={"running": False}).status_code == 200
    assert client.get("/api/status").json()["system"]["paused"] is True
    assert client.post("/api/run", json={"running": True}).status_code == 200
    assert store.paused is False
    assert client.post("/api/run", json={"running": "no"}).status_code == 400


def test_index_serves_dashboard(env):
    client, _ = env
    r = client.get("/")
    assert r.status_code == 200
    assert "Traffic Density Command Center" in r.text


def test_settings_page_served(env):
    client, _ = env
    r = client.get("/settings")
    assert r.status_code == 200
    assert "System Settings" in r.text


def test_status_endpoint(env):
    client, _ = env
    r = client.get("/api/status")
    assert r.status_code == 200
    body = r.json()
    for key in ("system", "counts", "density", "signal", "avg_speed_kmph"):
        assert key in body


def test_stats_endpoint(env):
    client, store = env
    store.set_density("LOW", 3)
    r = client.get("/api/stats")
    assert r.status_code == 200
    body = r.json()
    assert "density_history" in body and body["density_history"]
    assert "class_counts" in body


def test_get_settings_endpoint(env):
    client, _ = env
    r = client.get("/api/settings")
    assert r.status_code == 200
    body = r.json()
    for key in ("source", "model", "detector", "ppm", "density",
                "signals", "violations", "speed_limit_kmph"):
        assert key in body


def test_source_endpoint(env):
    client, _ = env
    ok = client.post("/api/source", json={"source": "0"})
    assert ok.status_code == 200
    bad = client.post("/api/source", json={"source": "   "})
    assert bad.status_code == 400
    missing = client.post("/api/source", json={})
    assert missing.status_code == 400


def test_model_endpoint(env):
    client, _ = env
    ok = client.post("/api/model", json={"model": "yolov8n.pt"})
    assert ok.status_code == 200
    bad = client.post("/api/model", json={"model": ""})
    assert bad.status_code == 400


def test_upload_rejects_bad_extension():
    pytest.importorskip("multipart")  # python-multipart required
    from fastapi import FastAPI
    # build a minimal app reusing the real create_app via a fake pipeline
    store = SystemStore()
    app = create_app(store, FakePipeline(store))
    client = TestClient(app)
    r = client.post("/api/upload",
                    files={"file": ("note.txt", b"hello", "text/plain")})
    assert r.status_code == 400
    assert "unsupported" in r.json()["error"]


def test_violations_flow(env):
    client, store = env
    assert client.get("/api/violations").json()["violations"] == []

    store.add_violation({"type": "OVERSPEED", "track_id": 3,
                         "time": "12:00:00", "detail": "test"})
    body = client.get("/api/violations").json()
    assert body["total"] == 1
    assert body["violations"][0]["type"] == "OVERSPEED"

    client.post("/api/violations/clear")
    assert client.get("/api/violations").json()["violations"] == []


def test_signal_get(env):
    client, _ = env
    r = client.get("/api/signal")
    assert r.status_code == 200
    assert "approach_A" in r.json()


def test_signal_endpoint_auto_and_validation(env):
    client, _ = env
    assert client.post("/api/signal", json={"mode": "auto"}).status_code == 200
    ok = client.post("/api/signal", json={"mode": "manual", "A": "GREEN", "B": "RED"})
    assert ok.status_code == 200
    bad = client.post("/api/signal", json={"mode": "manual", "A": "PURPLE", "B": "RED"})
    assert bad.status_code == 400
    bad_mode = client.post("/api/signal", json={"mode": "chaos"})
    assert bad_mode.status_code == 400


def test_settings_endpoint(env):
    client, _ = env
    good = client.post("/api/settings", json={"speed_limit_kmph": 80})
    assert good.status_code == 200
    empty = client.post("/api/settings", json={})
    assert empty.status_code == 400
    bad_range = client.post("/api/settings", json={"speed_limit_kmph": 9999})
    assert bad_range.status_code == 400


def test_calibration_endpoint(env):
    client, _ = env
    assert client.post("/api/calibration",
                       json={"lane_width_px": 200}).status_code == 200
    assert client.post("/api/calibration", json={}).status_code == 400


def test_snapshot_without_frame_is_404(env):
    client, _ = env
    assert client.get("/api/snapshot").status_code == 404


def test_snapshot_with_frame(env):
    client, store = env
    # tiny valid JPEG header bytes are enough for the transport test
    store.update_frame(b"\xff\xd8\xff\xd9", 30.0)
    r = client.get("/api/snapshot")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"