"""End-to-end style test: the demo engine + all analytics modules working
together on synthetic frames (no camera, no ML model required)."""
import numpy as np

from app.analytics import LineCounter, SpeedEstimator
from app.config import Config
from app.detector import DemoEngine
from app.density import DensityEstimator
from app.perspective import PPMCalibrator
from app.signals import SignalController
from app.store import SystemStore
from app.violations import ViolationEngine


def test_config_defaults_and_overrides():
    cfg = Config.load(None)
    assert cfg.get("density.window") == 15
    cfg.set("speed_limit_kmph", 75)
    assert cfg.get("speed_limit_kmph") == 75
    assert cfg.get("does.not.exist", "fallback") == "fallback"


def test_full_pipeline_on_synthetic_frames():
    """Simulate 200 frames of synthetic traffic through every module."""
    cfg = Config.load(None)
    store = SystemStore()
    engine = DemoEngine(seed=42)

    h, w = 720, 1280
    calib = PPMCalibrator(
        reference_y_frac=cfg.get("ppm.reference_y_frac"),
        lane_width_px=cfg.get("ppm.lane_width_px"),
        lane_width_m=cfg.get("ppm.lane_width_m"),
        frame_height=h)
    counter = LineCounter(cfg.get("counting.line_y_frac") * h)
    speeds = SpeedEstimator(calib)
    density = DensityEstimator(window=cfg.get("density.window"),
                               low_max=cfg.get("density.low_max"),
                               high_min=cfg.get("density.high_min"))
    signal = SignalController(auto=True)
    violations = ViolationEngine(speed_limit_kmph=cfg.get("speed_limit_kmph"),
                                 expected_direction="down", frame_height=h)

    frame = np.zeros((h, w, 3), dtype=np.uint8)
    total_crossings = 0
    ts = 0.0
    for i in range(200):
        ts += 1.0 / 30.0
        objects = engine.process(frame, ts)
        crossings = counter.update(objects)
        total_crossings += len(crossings)
        sp = speeds.update(objects, ts)
        for o in objects:
            o.speed_kmph = sp.get(o.track_id, 0.0)
        level = density.update(len(objects))
        signal.update(ts, len(objects))
        for v in violations.update(objects, ts, sp, crossings,
                                   signal.approach_state_dict()):
            store.add_violation(v)
        in_dir = cfg.get("counting.in_direction")
        for (_t, dirn, cls) in crossings:
            store.add_counts("in" if dirn == in_dir else "out", cls)
        store.set_density(level, len(objects))

    # synthetic vehicles move downward through the frame -> crossings happen
    assert store.total > 0
    assert store.counts.get("in", 0) > 0
    assert density.value in ("LOW", "MEDIUM", "HIGH")
    snap = store.snapshot()
    assert snap["counts"]["total"] == store.total
    assert snap["density"] == density.value
    # every violation recorded must be a well-formed dict
    for v in store.violations_list(200):
        assert v["type"] in ("OVERSPEED", "WRONG_WAY", "RED_LIGHT")
        assert isinstance(v["track_id"], int)