"""Configuration loading with sane defaults and deep-merge of user overrides."""
import copy
import json
import os

DEFAULT_CONFIG = {
    # Video source: a file path, an RTSP/HTTP URL, or "0" for the default webcam.
    "source": "uploads/highway.mp4",
    # Frames wider than this are downscaled before processing.
    "frame_width": 1280,
    # Processing throttle (the pipeline never exceeds this).
    "target_fps": 30,
    # YOLO model + inference settings.
    "model": "yolov8m.pt",
    "device": "",  # "" = auto, or "cpu" / "0"
    "detector": {
        "confidence": 0.30,
        # Inference resolution: higher finds smaller/farther vehicles.
        "imgsz": 960,
        # COCO class ids: car, motorcycle, bus, truck
        "classes": [2, 3, 5, 7],
    },
    "camera": {"overhead": False},   # True when looking straight down
    # Adaptive pixels-per-metre calibration (see app/perspective.py).
    "ppm": {
        "reference_y_frac": 0.85,  # image row used as the calibration reference
        "lane_width_px": 180,      # measured width of one lane at that row
        "lane_width_m": 3.5,       # real-world width of that lane
        "horizon_y_frac": 0.0,     # row where the road would vanish (may be < 0)
        "zoom": 1.0,               # lens: 1 = normal, 3 = telephoto
    },
    "counting": {
        "line_y_frac": 0.55,   # virtual counting line (fraction of frame height)
        "in_direction": "down", # traffic moving this way counts as "in"
        "flow_mode": "two_way"  # "two_way" learns lane flow; "one_way" is strict
    },
    # Density estimation: 15-frame sliding window majority voting.
    "density": {
        "window": 15,
        "low_max": 8,
        "high_min": 18
    },
    "speed_limit_kmph": 60,
    "signals": {
        "green_a_s": 20,
        "green_b_s": 14,
        "yellow_s": 4,
        "auto": True
    },
    "overlay": {"labels": True, "trails": True},
    "violations": {
        "overspeed": True,
        "wrong_way": True,
        "red_light": False
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


class Config:
    """Dotted-path accessor over the merged configuration dictionary."""

    def __init__(self, data: dict):
        self.data = copy.deepcopy(data)

    @classmethod
    def load(cls, path=None) -> "Config":
        data = copy.deepcopy(DEFAULT_CONFIG)
        if path and os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    user = json.load(fh)
                if isinstance(user, dict):
                    data = deep_merge(data, user)
            except (OSError, ValueError) as exc:
                print(f"[config] ignoring unreadable config file {path!r}: {exc}")
        return cls(data)

    def get(self, dotted: str, default=None):
        cur = self.data
        for part in dotted.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return default
        return cur

    def set(self, dotted: str, value) -> None:
        parts = dotted.split(".")
        cur = self.data
        for part in parts[:-1]:
            nxt = cur.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cur[part] = nxt
            cur = nxt
        cur[parts[-1]] = value

    def save(self, path: str) -> bool:
        """Persist the current configuration as JSON (best effort)."""
        try:
            tmp = f"{path}.tmp"          # write + rename: never half a file
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self.data, fh, indent=2)
            os.replace(tmp, path)
            return True
        except OSError as exc:
            print(f"[config] could not save {path}: {exc}")
            return False