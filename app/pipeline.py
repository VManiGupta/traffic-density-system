"""The processing pipeline: camera -> engine -> analytics -> store.

Runs on a daemon thread. All analysis modules are initialised lazily once
the first frame reveals the resolution, and every frame is wrapped in
defensive error handling so one bad frame can never kill the loop.

Runtime controls (used by the Settings page):
  apply_settings / apply_calibration  - validated live tuning, persisted
  set_source / set_model              - hot-swap video source / detection model
  set_running                         - stop / continue processing
"""
import logging
import threading
import time

import cv2

from .analytics import LineCounter, SpeedEstimator
from .camera import VideoSource
from .config import DEFAULT_CONFIG
from .density import DensityEstimator
from .detector import YoloEngine, build_engine
from .overlay import FrameOverlay
from .perspective import PPMCalibrator
from .signals import SignalController
from .violations import ViolationEngine

logger = logging.getLogger("pipeline")

# key -> (config path, caster, min, max)
SETTINGS_WHITELIST = {
    "speed_limit_kmph": ("speed_limit_kmph", float, 1.0, 300.0),
    "density.low_max": ("density.low_max", int, 1, 500),
    "density.high_min": ("density.high_min", int, 2, 1000),
    "density.window": ("density.window", int, 3, 120),
    "detector.confidence": ("detector.confidence", float, 0.05, 0.95),
    "detector.imgsz": ("detector.imgsz", int, 320, 1920),
    "target_fps": ("target_fps", float, 1.0, 60.0),
    "signals.green_a_s": ("signals.green_a_s", float, 1.0, 120.0),
    "signals.green_b_s": ("signals.green_b_s", float, 1.0, 120.0),
    "signals.yellow_s": ("signals.yellow_s", float, 1.0, 30.0),
}

# key -> ViolationEngine.enabled attribute
BOOL_SETTINGS = {
    "violations.overspeed": "overspeed",
    "violations.wrong_way": "wrong_way",
    "violations.red_light": "red_light",
}

OVERLAY_SETTINGS = {"overlay.labels": "show_labels", "overlay.trails": "show_trails"}
CHOICE_SETTINGS = {
    "counting.in_direction": ("down", "up"),
    "counting.flow_mode": ("two_way", "one_way"),
}
# Only official weights may be loaded: a .pt file can execute code when opened.
MODELS = ("yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt",
          "yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo11x.pt")

# key -> (config path, min, max)
CALIBRATION_WHITELIST = {
    "reference_y_frac": ("ppm.reference_y_frac", 0.2, 1.0),
    "lane_width_px": ("ppm.lane_width_px", 10.0, 20000.0),
    "lane_width_m": ("ppm.lane_width_m", 1.0, 15.0),
    "zoom": ("ppm.zoom", 0.3, 10.0),
    "horizon_y_frac": ("ppm.horizon_y_frac", -10.0, 0.9),
    "line_y_frac": ("counting.line_y_frac", 0.05, 0.95),
}

PER_VIDEO = ("ppm", "counting", "camera")

VALID_CLASS_IDS = (2, 3, 5, 7)  # car, motorcycle, bus, truck


class TrafficPipeline(threading.Thread):
    def __init__(self, store, config, config_path=None, paused=False):
        super().__init__(daemon=True, name="traffic-pipeline")
        self.store = store
        self.config = config
        self._config_path = config_path
        self._stop_event = threading.Event()
        self._paused = threading.Event()
        if paused:
            self.set_running(False)

        self.source = None
        self.engine = None
        self.calib = None
        self.counter = None
        self.speeds = None
        self.density = None
        self.signal = None
        self.violations = None
        self.overlay = None

        self._swap_lock = threading.Lock()
        self._next_source = None     # applied by the pipeline thread between
        self._next_engine = None     # frames, never while one is in use
        self._frame_h = 0
        self._size = None
        self._fps = 0.0
        self._last_frame_t = None
        self._target_fps = max(float(config.get("target_fps", 30) or 30), 1.0)

    @property
    def ready(self) -> bool:
        return all(x is not None for x in
                   (self.engine, self.counter, self.density,
                    self.signal, self.violations))

    # ------------------------------------------------------------------ run
    def run(self):
        self.store.set_status(running=True)
        source = self.config.get("source", "0")
        self.source = VideoSource(source)
        self.store.source = str(source)
        self.store.set_mode("loading")
        try:
            self._use_engine(build_engine(self.config))
        except Exception:
            logger.exception("engine build failed")

        while not self._stop_event.is_set():
            try:
                self._apply_swaps()
                if self._paused.is_set():
                    self._idle()
                    continue
                item = self.source.read(self._target_fps)
            except Exception:
                logger.exception("source read error")
                item = None
            if item is None:
                self.store.set_status(connected=False)
                self._stop_event.wait(0.3)
                continue
            frame, ts = item
            self.store.set_status(connected=True)

            max_w = int(self.config.get("frame_width", 1280))
            if frame.shape[1] > max_w:
                scale = max_w / frame.shape[1]
                frame = cv2.resize(frame, (max_w, int(frame.shape[0] * scale)),
                                   interpolation=cv2.INTER_AREA)
            try:
                size = (frame.shape[1], frame.shape[0])
                if not self.ready or size != self._size:
                    self._init_modules(*size)
                if self.source.looped:
                    self._reset_tracks()
                    self.store.loops = self.source.loops
                self._process_frame(frame, ts)
            except Exception:
                logger.exception("frame processing error (skipping frame)")
                self._stop_event.wait(0.05)

            now = time.monotonic()
            if self._last_frame_t is not None:
                inst = 1.0 / max(now - self._last_frame_t, 1e-3)
                self._fps = inst if self._fps <= 0 else 0.9 * self._fps + 0.1 * inst
            self._last_frame_t = now

        if self.source is not None:
            self.source.release()
        self.store.set_status(running=False, connected=False)

    def set_running(self, running: bool):
        """Continue or stop processing. Counts are kept while stopped."""
        if running:
            self._paused.clear()
        else:
            self._paused.set()
        self.store.paused = not running
        return True, "running" if running else "stopped"

    def _idle(self):
        """Wait while stopped, without reading or analysing video."""
        if self._last_frame_t is not None:
            self._last_frame_t = None
            self._fps = self.store.fps = 0.0
            # close a live stream so it is not decoded in the background
            if not self.source.is_file:
                self.source.release()
                self.source = VideoSource(self.source.source)
                if self.ready:
                    self._reset_tracks()
        self._stop_event.wait(0.1)

    def _use_engine(self, engine):
        self.engine = engine
        self.store.set_mode(engine.mode)
        self.store.message = getattr(engine, "error", "")
        self.store.model = getattr(engine, "model_name", "simulator")

    def _apply_swaps(self):
        with self._swap_lock:
            source, self._next_source = self._next_source, None
            engine, self._next_engine = self._next_engine, None
        if engine is not None:
            self._use_engine(engine)
        if source is not None:
            old, self.source = self.source, source
            if old is not None:
                old.release()
            self.store.reset_analytics()
            self.store.clear_frame()
            self.store.source = str(self.config.get("source"))
            self._size = None            # rebuild every per-video module
            if self.engine is not None:
                self.engine.overhead = bool(self.config.get("camera.overhead"))
                self.engine.reset()

    def _reset_tracks(self):
        """The video jumped: old tracks must not join up with new ones."""
        for part in (self.engine, self.counter, self.speeds, self.overlay):
            part.reset()

    def stop(self, timeout=5.0):
        self._stop_event.set()
        if self.is_alive():
            self.join(timeout=timeout)

    # ------------------------------------------------------------- modules
    def _init_modules(self, w, h):
        cfg = self.config
        self._frame_h = float(h)
        self.store.frame_size = [w, h]
        self.calib = PPMCalibrator(
            reference_y_frac=cfg.get("ppm.reference_y_frac", 0.85),
            lane_width_px=cfg.get("ppm.lane_width_px", 180),
            lane_width_m=cfg.get("ppm.lane_width_m", 3.5),
            frame_height=h, frame_width=w,
            horizon_y_frac=cfg.get("ppm.horizon_y_frac", 0.0),
            zoom=cfg.get("ppm.zoom", 1.0))
        line_y = float(cfg.get("counting.line_y_frac", 0.55)) * h
        self.counter = LineCounter(line_y)
        self.speeds = SpeedEstimator(
            self.calib, frame_size=(w, h),
            overhead=bool(cfg.get("camera.overhead", False)))
        self.density = DensityEstimator(
            window=int(cfg.get("density.window", 15)),
            low_max=int(cfg.get("density.low_max", 8)),
            high_min=int(cfg.get("density.high_min", 18)))
        self.signal = self.signal or SignalController(
            green_a=cfg.get("signals.green_a_s", 20),
            green_b=cfg.get("signals.green_b_s", 14),
            yellow=cfg.get("signals.yellow_s", 4),
            auto=bool(cfg.get("signals.auto", True)))
        self.violations = ViolationEngine(
            speed_limit_kmph=cfg.get("speed_limit_kmph", 60),
            expected_direction=cfg.get("counting.in_direction", "down"),
            enabled=cfg.get("violations", {}),
            frame_height=h, frame_width=w,
            flow_mode=cfg.get("counting.flow_mode", "two_way"),
            overspeed_frames=6, tolerance=0.03)
        self.overlay = FrameOverlay(line_y)
        for key, attr in OVERLAY_SETTINGS.items():
            setattr(self.overlay, attr, bool(cfg.get(key, True)))
        self._size = (w, h)
        self.store.set_mode(self.engine.mode if self.engine else "unknown")
        self.store.speed_limit_kmph = float(cfg.get("speed_limit_kmph", 60))
        logger.info("pipeline modules ready (%dx%d)", w, h)

    # -------------------------------------------------------------- frame
    def _process_frame(self, frame, ts):
        objects = self.engine.process(frame, ts) if self.engine else []
        self.store.device = getattr(self.engine, "device", "")

        crossings = self.counter.update(objects)
        speeds = self.speeds.update(objects, ts)
        for o in objects:
            o.speed_kmph = round(speeds.get(o.track_id, 0.0), 1)

        level = self.density.update(len(objects))
        self.signal.update(time.monotonic(), len(objects))
        sig_states = self.signal.approach_state_dict()

        by_id = {o.track_id: o for o in objects}
        for v in self.violations.update(objects, ts, speeds, crossings, sig_states):
            o = by_id.get(v["track_id"])
            if o is not None:
                v["speed_kmph"] = o.speed_kmph
                v["vehicle"] = o.cls_name
                v["image"] = self._evidence(frame, o)
                self.overlay.alert(o.track_id)
            self.store.add_violation(v)

        in_dir = self.config.get("counting.in_direction", "down")
        for (_tid, dirn, cls_name) in crossings:
            self.store.add_counts("in" if dirn == in_dir else "out", cls_name)
            self.overlay.crossed()

        moving = [s for s in speeds.values() if s > 3.0]
        if moving:
            self.store.record_speed(sum(moving) / len(moving))

        self.store.set_density(level, len(objects))
        self.store.set_signal(self.signal.state())

        annotated = self.overlay.draw(
            frame, objects, self.engine.mode if self.engine else "unknown")
        ok, buf = cv2.imencode(".jpg", annotated,
                               [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok:
            self.store.update_frame(buf.tobytes(), self._fps)

    @staticmethod
    def _evidence(frame, o):
        """JPEG crop of the vehicle (taken before anything is drawn on it)."""
        h, w = frame.shape[:2]
        mx, my = (o.x2 - o.x1) * 0.25, (o.y2 - o.y1) * 0.25
        crop = frame[int(max(o.y1 - my, 0)):int(min(o.y2 + my, h)),
                     int(max(o.x1 - mx, 0)):int(min(o.x2 + mx, w))]
        if crop.size == 0:
            return None
        if crop.shape[1] > 320:
            crop = cv2.resize(crop, (320, max(1, int(crop.shape[0] * 320 / crop.shape[1]))))
        ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return buf.tobytes() if ok else None

    # ------------------------------------------------------- API controls
    def get_settings(self) -> dict:
        """Current configuration, shaped for the Settings page."""
        cfg = self.config
        return {
            "source": cfg.get("source"),
            "model": cfg.get("model"),
            "target_fps": cfg.get("target_fps"),
            "detector": {
                "confidence": cfg.get("detector.confidence"),
                "classes": cfg.get("detector.classes"),
                "imgsz": cfg.get("detector.imgsz"),
            },
            "models": list(MODELS),
            "overlay": dict(cfg.get("overlay", {})),
            "camera": dict(cfg.get("camera", {})),
            "ppm": dict(cfg.get("ppm", {})),
            "counting": dict(cfg.get("counting", {})),
            "density": dict(cfg.get("density", {})),
            "speed_limit_kmph": cfg.get("speed_limit_kmph"),
            "signals": dict(cfg.get("signals", {})),
            "violations": dict(cfg.get("violations", {})),
        }

    def apply_settings(self, updates: dict):
        if not isinstance(updates, dict) or not updates:
            return False, "no settings provided"
        allowed = set(SETTINGS_WHITELIST) | set(BOOL_SETTINGS) \
            | set(OVERLAY_SETTINGS) | set(CHOICE_SETTINGS) | {"detector.classes", "camera.overhead"}
        unknown = [k for k in updates if k not in allowed]
        if unknown:
            return False, "unknown settings: " + ", ".join(unknown)

        # 1) validate numbers first so nothing is partially applied
        parsed = {}
        for key, (_cfg_path, caster, lo, hi) in SETTINGS_WHITELIST.items():
            if key not in updates:
                continue
            try:
                val = caster(updates[key])
            except (TypeError, ValueError):
                return False, f"{key} must be a number"
            if not (lo <= val <= hi):
                return False, f"{key} out of range [{lo}, {hi}]"
            parsed[key] = val
        if "detector.imgsz" in parsed:       # YOLO needs multiples of 32
            parsed["detector.imgsz"] = round(parsed["detector.imgsz"] / 32) * 32
        low = parsed.get("density.low_max", self.config.get("density.low_max", 8))
        high = parsed.get("density.high_min", self.config.get("density.high_min", 18))
        if high <= low:
            return False, "density.high_min must be greater than density.low_max"

        # 2) validate booleans, choices and the vehicle-class list
        for key, options in CHOICE_SETTINGS.items():
            if key in updates and updates[key] not in options:
                return False, f"{key} must be one of {', '.join(options)}"
        for key in (*BOOL_SETTINGS, *OVERLAY_SETTINGS, "camera.overhead"):
            if key in updates and not isinstance(updates[key], bool):
                return False, f"{key} must be a boolean"
        classes = None
        if "detector.classes" in updates:
            classes = updates["detector.classes"]
            if (not isinstance(classes, list) or not classes
                    or not all(isinstance(c, int) and c in VALID_CLASS_IDS
                               for c in classes)):
                return False, ("detector.classes must be a non-empty list of "
                               f"{list(VALID_CLASS_IDS)}")

        # 3) apply everything
        for key, val in parsed.items():
            self.config.set(SETTINGS_WHITELIST[key][0], val)
        for key in (*BOOL_SETTINGS, *OVERLAY_SETTINGS, *CHOICE_SETTINGS, "camera.overhead"):
            if key in updates:
                self.config.set(key, updates[key])
        if classes is not None:
            self.config.set("detector.classes", classes)

        if self.ready:
            if "speed_limit_kmph" in parsed:
                self.violations.speed_limit = parsed["speed_limit_kmph"]
            if "density.low_max" in parsed:
                self.density.low_max = parsed["density.low_max"]
            if "density.high_min" in parsed:
                self.density.high_min = parsed["density.high_min"]
            if "density.window" in parsed:
                self.density.set_window(parsed["density.window"])
            if "signals.green_a_s" in parsed:
                self.signal.green_a = parsed["signals.green_a_s"]
            if "signals.green_b_s" in parsed:
                self.signal.green_b = parsed["signals.green_b_s"]
            if "signals.yellow_s" in parsed:
                self.signal.yellow = parsed["signals.yellow_s"]
            for key, attr in BOOL_SETTINGS.items():
                if key in updates:
                    self.violations.enabled[attr] = bool(updates[key])
            for key, attr in OVERLAY_SETTINGS.items():
                if key in updates:
                    setattr(self.overlay, attr, updates[key])
            if "counting.in_direction" in updates:
                self.violations.expected_direction = updates["counting.in_direction"]
            if "counting.flow_mode" in updates:
                self.violations.flow_mode = updates["counting.flow_mode"]
        if "camera.overhead" in updates and hasattr(self.engine, "overhead"):
            self.engine.overhead = updates["camera.overhead"]
            if self.speeds is not None:
                self.speeds.overhead = updates["camera.overhead"]
        if "detector.imgsz" in parsed and hasattr(self.engine, "imgsz"):
            self.engine.imgsz = parsed["detector.imgsz"]
        if classes is not None and self.engine is not None \
                and hasattr(self.engine, "classes"):
            self.engine.classes = classes
        if "detector.confidence" in parsed and self.engine is not None \
                and hasattr(self.engine, "conf"):
            self.engine.conf = parsed["detector.confidence"]
        if "target_fps" in parsed:
            self._target_fps = parsed["target_fps"]

        self.store.speed_limit_kmph = float(
            self.config.get("speed_limit_kmph", 60))
        self._persist()
        return True, "settings applied"

    def apply_calibration(self, updates: dict):
        if not isinstance(updates, dict) or not updates:
            return False, "no calibration values provided"
        unknown = [k for k in updates if k not in CALIBRATION_WHITELIST]
        if unknown:
            return False, "unknown calibration keys: " + ", ".join(unknown)

        parsed = {}
        for key, (_cfg_path, lo, hi) in CALIBRATION_WHITELIST.items():
            if key not in updates:
                continue
            try:
                val = float(updates[key])
            except (TypeError, ValueError):
                return False, f"{key} must be a number"
            if not (lo <= val <= hi):
                return False, f"{key} out of range [{lo}, {hi}]"
            parsed[key] = val

        ref = parsed.get("reference_y_frac", self.config.get("ppm.reference_y_frac", 0.85))
        hz = parsed.get("horizon_y_frac", self.config.get("ppm.horizon_y_frac", 0.0))
        if hz >= ref - 0.05:
            return False, "the horizon must be above the reference row"
        for key, val in parsed.items():
            self.config.set(CALIBRATION_WHITELIST[key][0], val)

        if self.calib is not None:
            try:
                self.calib.set_geometry(
                    reference_y_frac=parsed.get("reference_y_frac"),
                    lane_width_px=parsed.get("lane_width_px"),
                    lane_width_m=parsed.get("lane_width_m"),
                    horizon_y_frac=parsed.get("horizon_y_frac"),
                    zoom=parsed.get("zoom"),
                    frame_height=self._frame_h or None)
                self.speeds.reset()
            except ValueError as exc:
                return False, str(exc)
        if "line_y_frac" in parsed and self.counter is not None and self._frame_h:
            self.counter.line_y = parsed["line_y_frac"] * self._frame_h
            if self.overlay is not None:
                self.overlay.line_y = self.counter.line_y
        self._persist()
        return True, "calibration updated"

    def set_source(self, source):
        """Hot-swap the video source (path, webcam index or stream URL)."""
        source = str(source).strip()
        if not source or len(source) > 500:
            return False, "source must be 1-500 characters"
        new = VideoSource(source)
        if not new.open():
            new.release()
            return False, f"could not open {source!r}"
        if new.is_file:
            ok, _ = new.cap.read()
            if not ok:
                new.release()
                return False, f"{source!r} contains no readable video"
            new.open()
        # every camera angle needs its own calibration: remember one per source
        profiles = self.config.get("profiles") or {}
        profiles[str(self.config.get("source"))] = {
            k: dict(self.config.get(k, {})) for k in PER_VIDEO}
        base = {k: dict(DEFAULT_CONFIG[k]) for k in PER_VIDEO}
        for k, default in base.items():
            self.config.set(k, {**default, **profiles.get(source, {}).get(k, {})})
        self.config.set("profiles", profiles)
        self.config.set("source", source)
        with self._swap_lock:
            stale, self._next_source = self._next_source, new
        if stale is not None:
            stale.release()
        self._persist()
        logger.info("video source switched to %r", source)
        return True, f"source switched to {source}"

    def set_model(self, name: str):
        """Load another detection model, then swap it in between frames."""
        name = str(name).strip()
        if name not in MODELS:
            return False, "model must be one of " + ", ".join(MODELS)
        old_model = self.config.get("model")
        self.config.set("model", name)
        try:
            engine = YoloEngine(self.config)
        except Exception as exc:
            self.config.set("model", old_model)
            return False, f"could not load {name}: {exc}"
        with self._swap_lock:
            self._next_engine = engine
        self._persist()
        return True, f"detection model set to {name}"

    def set_signal_mode(self, mode: str, A=None, B=None):
        if not self.ready:
            return False, "pipeline not ready yet (waiting for video)"
        if mode == "auto":
            self.signal.set_auto()
            return True, "automatic signal control resumed"
        if mode == "manual":
            try:
                self.signal.set_manual(str(A or ""), str(B or ""))
            except ValueError:
                return False, "A and B must be GREEN, YELLOW or RED"
            return True, f"manual override: A={self.signal.approach_state('A')}, " \
                         f"B={self.signal.approach_state('B')}"
        return False, "mode must be 'auto' or 'manual'"

    def _persist(self):
        if self._config_path:
            self.config.save(self._config_path)