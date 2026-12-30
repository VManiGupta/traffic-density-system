"""One test per bug that made results wrong on real footage."""
import time

import cv2
import numpy as np
import pytest

from app.analytics import LineCounter, SpeedEstimator
from app.camera import VideoSource
from app.config import Config
from app.perspective import PPMCalibrator
from app.pipeline import TrafficPipeline
from app.store import SystemStore
from app.types import TrackedObject
from app.violations import ViolationEngine


def obj(tid, cx, cy, half=20):
    return TrackedObject(tid, cx - half, cy - half, cx + half, cy + half, 0.9, 2, "car")


@pytest.fixture()
def clip(tmp_path):
    path = str(tmp_path / "clip.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    for i in range(12):
        out.write(np.full((48, 64, 3), i * 20, np.uint8))
    out.release()
    return path


def test_file_timestamps_follow_the_video_not_the_processor(clip):
    src = VideoSource(clip)
    stamps = [src.read(60)[1] for _ in range(5)]
    assert np.diff(stamps) == pytest.approx([0.1] * 4)
    src.release()


def test_file_loops_without_a_stall_and_time_keeps_rising(clip):
    src = VideoSource(clip)
    t0, stamps, looped = time.monotonic(), [], 0
    for _ in range(26):
        frame, ts = src.read(60)
        stamps.append(ts)
        looped += src.looped
    assert looped >= 2 and all(np.diff(stamps) > 0)
    assert time.monotonic() - t0 < 4.0
    src.release()


def test_speed_is_the_same_near_and_far():
    """A car at a constant 25 m/s must read ~90 km/h at every distance."""
    cal = PPMCalibrator(0.85, 216, 3.75, 720, 1280, 0.235, zoom=3.2)
    rows = np.linspace(cal.horizon_y + 40, 715, 6000)
    along = np.array([cal.to_ground(640, y)[1] for y in rows])
    est = SpeedEstimator(cal)
    readings = []
    for i in range(100):
        ts = i / 25
        y = float(np.interp(-(150 - 25 * ts), -along, rows))
        if y >= 714:
            break
        speed = est.update([obj(1, 640, y - 20)], ts)[1]
        if speed:
            readings.append(speed)
    assert len(readings) > 20
    assert min(readings) > 85 and max(readings) < 95


def test_vehicle_waiting_on_the_line_is_counted_once():
    lc = LineCounter(100)
    events = []
    for y in (90, 103, 97, 104, 96, 110):
        events += lc.update([obj(1, 50, y)])
    assert len(events) == 1


def test_crossing_during_a_detection_gap_is_counted():
    lc = LineCounter(100)
    lc.update([obj(1, 50, 90)])
    lc.update([])
    assert len(lc.update([obj(1, 50, 110)])) == 1


def drive(engine, tid, x, ys, t0):
    found = []
    for i, y in enumerate(ys):
        found += engine.update([obj(tid, x, y)], t0 + i / 10, {}, [],
                               {"A": "GREEN", "B": "GREEN"})
    return found


def test_two_way_road_only_flags_the_real_wrong_way_driver():
    eng = ViolationEngine(frame_height=720, frame_width=1280, flow_mode="two_way")
    down, up = range(50, 700, 20), range(700, 50, -20)
    for n in range(8):
        assert drive(eng, 100 + n, 300, down, n * 10) == []
        assert drive(eng, 200 + n, 900, up, n * 10 + 5) == []
    found = drive(eng, 999, 300, up, 200)
    assert [v["type"] for v in found] == ["WRONG_WAY"]


def test_clearing_violations_also_clears_the_total():
    store = SystemStore()
    store.add_violation({"type": "OVERSPEED", "track_id": 1, "image": b"x"})
    assert store.evidence(store.violations_list()[0]["id"]) == b"x"
    store.clear_violations()
    assert store.snapshot()["violations_total"] == 0


def pipeline(tmp_path):
    cfg = Config.load(None)
    return TrafficPipeline(SystemStore(), cfg, str(tmp_path / "config.json"))


def test_only_official_models_can_be_loaded(tmp_path):
    ok, msg = pipeline(tmp_path).set_model("/tmp/evil.pt")
    assert not ok and "must be one of" in msg


def test_inverted_density_thresholds_are_rejected(tmp_path):
    p = pipeline(tmp_path)
    assert not p.apply_settings({"density.low_max": 30, "density.high_min": 10})[0]
    assert not p.apply_settings({"density.low_max": 400})[0]


def test_each_video_keeps_its_own_calibration(tmp_path, clip):
    p = pipeline(tmp_path)
    first = p.config.get("source")
    p.apply_calibration({"lane_width_px": 222, "zoom": 3})
    assert p.set_source(clip)[0]
    assert p.config.get("ppm.lane_width_px") == 180
    p.config.set("source", clip)
    profiles = p.config.get("profiles")
    assert profiles[first]["ppm"]["lane_width_px"] == 222


def test_no_speed_is_reported_where_it_cannot_be_measured():
    cal = PPMCalibrator(0.85, 216, 3.75, 720, 1280, 0.235, zoom=3.2)
    est = SpeedEstimator(cal)
    for i in range(50):              # one-pixel jitter near the horizon
        speed = est.update([obj(1, 640, 190 + i % 2)], i / 25)[1]
    assert speed == 0
