from app.types import TrackedObject
from app.analytics import LineCounter, SpeedEstimator


def obj(tid, cx, cy, cls="car", cls_id=2):
    return TrackedObject(tid, cx - 20, cy - 12, cx + 20, cy + 12, 0.9, cls_id, cls)


# ------------------------- LineCounter -------------------------

def test_line_counter_counts_downward_crossing_once():
    lc = LineCounter(100)
    assert lc.update([obj(1, 50, 80)]) == []          # above the line
    events = lc.update([obj(1, 50, 120)])             # crosses downward
    assert events == [(1, "down", "car")]
    assert lc.update([obj(1, 50, 130)]) == []         # no double count


def test_line_counter_counts_upward_crossing():
    lc = LineCounter(100)
    lc.update([obj(1, 50, 120)])
    events = lc.update([obj(1, 50, 80)])
    assert events == [(1, "up", "car")]


def test_line_counter_multiple_tracks():
    lc = LineCounter(100)
    lc.update([obj(1, 30, 80), obj(2, 90, 120)])
    events = lc.update([obj(1, 30, 120), obj(2, 90, 80)])
    directions = sorted(e[1] for e in events)
    assert directions == ["down", "up"]


def test_line_counter_ignores_jumps_within_side():
    lc = LineCounter(100)
    lc.update([obj(1, 50, 90)])
    assert lc.update([obj(1, 50, 95)]) == []


# ------------------------- SpeedEstimator -------------------------

class StubCalibrator:
    """1 pixel == 1 metre, so speeds are exact."""
    def to_meters(self, px, y):
        return px


def test_speed_estimator_exact_motion():
    se = SpeedEstimator(StubCalibrator(), min_dt=0.35, smoothing=1.0)
    o1 = obj(1, 0, 100)
    out = se.update([o1], 0.0)
    assert out[1] == 0.0  # not enough history yet

    o2 = obj(1, 5, 100)   # 5 px in 0.5 s -> 10 m/s -> 36 km/h
    out = se.update([o2], 0.5)
    assert abs(out[1] - 36.0) < 0.5


def test_speed_estimator_caps_extreme_values():
    se = SpeedEstimator(StubCalibrator(), min_dt=0.1, max_kmph=250.0,
                        smoothing=1.0)
    se.update([obj(1, 0, 0)], 0.0)
    out = se.update([obj(1, 1000, 0)], 0.5)  # absurd, must be clamped
    assert out[1] <= 250.0


def test_speed_estimator_smooths_over_time():
    se = SpeedEstimator(StubCalibrator(), min_dt=0.35, smoothing=0.5)
    x = 0.0
    for i in range(8):
        x += 5.0
        se.update([obj(1, x, 100)], i * 0.5)
    speed = se.update([obj(1, x + 5.0, 100)], 4.0)[1]
    assert abs(speed - 36.0) < 5.0  # steady 36 km/h maintained