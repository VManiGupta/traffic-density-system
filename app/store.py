"""Thread-safe shared state between the processing pipeline and the API."""
import threading
import time
from collections import Counter, deque


class SystemStore:
    def __init__(self):
        self._lock = threading.RLock()
        self.started_at = time.time()
        self.running = False
        self.paused = False      # stopped by the user
        self.connected = False
        self.mode = "initialising"
        self.fps = 0.0
        self.message = ""        # why the engine is degraded, if it is
        self.device = ""
        self.model = ""
        self.loops = 0
        self.frame_size = [0, 0]
        self.source = ""

        self._frame = None
        self._frame_seq = 0

        self.counts = Counter()          # {"in": n, "out": n}
        self.total = 0
        self.class_counts = Counter()
        self.speeds = deque(maxlen=200)  # recent per-frame average speeds
        self.density_history = deque(maxlen=300)
        self.violations = deque(maxlen=200)
        self.violation_total = 0
        self.violation_types = Counter()
        self._violation_seq = 0
        self._evidence = {}              # violation id -> JPEG crop
        self.last_violation_ts = 0.0

        self.density = "UNKNOWN"
        self.vehicles_active = 0
        self.speed_limit_kmph = 60.0
        self.signal = {
            "mode": "auto",
            "phase": "A",
            "approach_A": "GREEN",
            "approach_B": "RED",
            "cycle": 0,
        }

    # ---- frames -------------------------------------------------------
    def update_frame(self, jpeg: bytes, fps: float) -> None:
        with self._lock:
            self._frame = jpeg
            self._frame_seq += 1
            self.fps = fps

    def get_frame(self):
        with self._lock:
            return self._frame, self._frame_seq

    def get_jpeg(self):
        with self._lock:
            return self._frame

    def clear_frame(self) -> None:
        with self._lock:
            self._frame = None

    # ---- status -------------------------------------------------------
    def set_status(self, connected=None, running=None, mode=None) -> None:
        with self._lock:
            if connected is not None:
                self.connected = connected
            if running is not None:
                self.running = running
            if mode is not None:
                self.mode = mode

    def set_mode(self, mode: str) -> None:
        with self._lock:
            self.mode = mode

    # ---- analytics ----------------------------------------------------
    def add_counts(self, direction: str, cls_name: str) -> None:
        with self._lock:
            self.counts[direction] += 1
            self.total += 1
            self.class_counts[cls_name] += 1

    def record_speed(self, kmh: float) -> None:
        with self._lock:
            self.speeds.append(float(kmh))

    def set_density(self, level: str, active_count: int) -> None:
        with self._lock:
            self.density = level
            self.vehicles_active = int(active_count)
            now = time.time()
            last = self.density_history[-1] if self.density_history else None
            if last is not None and now - last["ts"] < 1.0:
                # one point per second: keep that second's peak
                last["count"] = max(last["count"], int(active_count))
                last["density"] = level
            else:
                self.density_history.append({
                    "ts": now, "density": level, "count": int(active_count)})

    def set_signal(self, state: dict) -> None:
        with self._lock:
            self.signal = dict(state)

    # ---- violations ---------------------------------------------------
    def add_violation(self, violation: dict) -> None:
        with self._lock:
            self.violation_total += 1
            self._violation_seq += 1
            violation["id"] = self._violation_seq
            image = violation.pop("image", None)
            violation["has_image"] = image is not None
            if image is not None:
                self._evidence[violation["id"]] = image
                while len(self._evidence) > self.violations.maxlen:
                    self._evidence.pop(next(iter(self._evidence)))
            self.violations.appendleft(violation)
            self.violation_types[violation["type"]] += 1
            self.last_violation_ts = time.time()

    def violations_list(self, limit: int = 50):
        with self._lock:
            return list(self.violations)[:max(1, int(limit))]

    def clear_violations(self) -> None:
        with self._lock:
            self.violations.clear()
            self.violation_types.clear()
            self._evidence.clear()
            self.violation_total = 0

    def evidence(self, violation_id: int):
        with self._lock:
            return self._evidence.get(violation_id)

    def reset_analytics(self) -> None:
        """Start counting afresh (new video source or manual reset)."""
        with self._lock:
            self.counts.clear()
            self.class_counts.clear()
            self.total = 0
            self.speeds.clear()
            self.density_history.clear()
            self.density = "UNKNOWN"
            self.vehicles_active = 0
            self.loops = 0
            self.clear_violations()

    # ---- API payloads --------------------------------------------------
    def avg_speed(self) -> float:
        with self._lock:
            if not self.speeds:
                return 0.0
            return sum(self.speeds) / len(self.speeds)

    def snapshot(self) -> dict:
        with self._lock:
            avg = (sum(self.speeds) / len(self.speeds)) if self.speeds else 0.0
            return {
                "system": {
                    "running": self.running,
                    "paused": self.paused,
                    "has_frame": self._frame is not None,
                    "connected": self.connected,
                    "mode": self.mode,
                    "message": self.message,
                    "device": self.device,
                    "model": self.model,
                    "loops": self.loops,
                    "source": self.source,
                    "frame_size": list(self.frame_size),
                    "fps": round(self.fps, 1),
                    "uptime_s": round(time.time() - self.started_at, 1),
                },
                "counts": {
                    "total": self.total,
                    "in": self.counts.get("in", 0),
                    "out": self.counts.get("out", 0),
                    "active": self.vehicles_active,
                },
                "avg_speed_kmph": round(avg, 1),
                "speed_limit_kmph": self.speed_limit_kmph,
                "density": self.density,
                "violations_total": self.violation_total,
                "signal": dict(self.signal),
            }

    def stats(self) -> dict:
        snap = self.snapshot()
        with self._lock:
            snap["class_counts"] = dict(self.class_counts)
            snap["density_history"] = list(self.density_history)[-180:]
            snap["recent_speeds"] = [round(s, 1) for s in list(self.speeds)[-50:]]
            snap["violation_types"] = dict(self.violation_types)
            snap["last_violation_ts"] = self.last_violation_ts
        return snap