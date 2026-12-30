"""Detection engines.

``YoloEngine``  - Ultralytics YOLOv8m + ByteTrack (production path).
``DemoEngine``  - synthetic traffic generator + IoU tracker, so the system
                  runs end-to-end (dashboard, API, analytics) with no camera,
                  no model weights and no torch installed.
``build_engine`` picks YOLO when available and degrades gracefully.
"""
import logging
import os
from collections import Counter
from types import SimpleNamespace

import numpy as np

from .tracker import IoUTracker
from .types import Detection, TrackedObject

logger = logging.getLogger("detector")
MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

# COCO ids: 2=car, 3=motorcycle, 5=bus, 7=truck
VEHICLE_CLASSES = [(2, "car"), (3, "motorcycle"), (5, "bus"), (7, "truck")]
CLASS_WEIGHTS = [0.62, 0.14, 0.09, 0.15]
# Seen from straight above, YOLO (trained on street-level photos) takes car
# roofs for these. No such object is car-sized on a road, so an overhead
# camera can safely count them as cars: airplane, boat, suitcase, frisbee,
# skateboard, bottle, mouse, remote, cell phone, sink.
OVERHEAD_LOOKALIKES = (4, 8, 28, 29, 36, 39, 64, 65, 67, 71)
_CLASS_SCALE = {"car": 1.0, "motorcycle": 0.6, "bus": 1.5, "truck": 1.4}


class MockDetector:
    """Generates plausible synthetic vehicle motion for demo/offline mode."""

    def __init__(self, seed=7, max_vehicles=14):
        import random
        self._random = random.Random(seed)
        self.max_vehicles = int(max_vehicles)
        self._vehicles = []
        self._last_t = None

    def detect(self, frame, ts):
        h, w = frame.shape[:2]
        if self._last_t is None:
            self._last_t = ts
            return []
        dt = min(max(ts - self._last_t, 0.0), 0.5)
        self._last_t = ts

        bw = max(w * 0.05, 34.0)
        bh = max(h * 0.07, 26.0)

        for v in self._vehicles:
            v["x"] += v["vx"] * dt
            v["y"] += v["vy"] * dt
        self._vehicles = [v for v in self._vehicles if -bh <= v["y"] <= h + bh]

        spawn_p = min(0.85, 3.0 * dt)
        if len(self._vehicles) < self.max_vehicles and self._random.random() < spawn_p:
            down = self._random.random() > 0.08  # a few wrong-way vehicles
            cid, cname = self._random.choices(
                VEHICLE_CLASSES, weights=CLASS_WEIGHTS)[0]
            self._vehicles.append({
                "x": self._random.uniform(bw, max(w - bw, bw + 1)),
                # "down" traffic enters from the top; "up" from the bottom
                "y": -bh / 2 if down else h + bh / 2,
                "vx": self._random.uniform(-18, 18),
                "vy": self._random.uniform(240, 520) if down
                        else -self._random.uniform(240, 380),
                "cls_id": cid,
                "cls_name": cname,
            })

        dets = []
        for v in self._vehicles:
            scale = _CLASS_SCALE.get(v["cls_name"], 1.0)
            hw, hh = bw * scale / 2.0, bh * scale / 2.0
            dets.append(Detection(
                x1=v["x"] - hw, y1=v["y"] - hh, x2=v["x"] + hw, y2=v["y"] + hh,
                conf=0.92, cls_id=v["cls_id"], cls_name=v["cls_name"]))
        return dets


class DemoEngine:
    """MockDetector + IoUTracker behind the standard engine interface."""
    mode = "demo"
    device = "none"
    error = ""

    def __init__(self, seed=7):
        self.detector = MockDetector(seed=seed)
        self.tracker = IoUTracker()

    def process(self, frame, ts):
        dets = self.detector.detect(frame, ts)
        return self.tracker.update(dets, ts)

    def reset(self):
        pass


class YoloEngine:
    """Ultralytics YOLO detection + ByteTrack multi-object tracking."""
    mode = "yolo"

    def __init__(self, config):
        import torch
        from ultralytics import YOLO  # raises if not installed -> fallback

        self.conf = float(config.get("detector.confidence", 0.30))
        self.classes = list(config.get("detector.classes", [2, 3, 5, 7]))
        self.imgsz = int(config.get("detector.imgsz", 960))
        self.overhead = bool(config.get("camera.overhead", False))
        self.model_name = config.get("model", "yolov8m.pt")
        self.device = str(config.get("device") or
                          ("cuda:0" if torch.cuda.is_available() else "cpu"))
        os.makedirs(MODEL_DIR, exist_ok=True)
        self.model = YOLO(os.path.join(MODEL_DIR, os.path.basename(self.model_name)))
        self._last_id = 0
        self.reset()
        # warm up now, so load problems surface here and not mid-stream
        self._predict(np.zeros((360, 640, 3), dtype=np.uint8))

    def reset(self):
        """Forget all tracks (new video / loop) while keeping ids unique."""
        from ultralytics.trackers.byte_tracker import BYTETracker
        self._tracker_conf = self.conf
        self._tracker = BYTETracker(SimpleNamespace(
            tracker_type="bytetrack", track_high_thresh=self.conf,
            track_low_thresh=min(0.1, self.conf), new_track_thresh=self.conf,
            track_buffer=30, match_thresh=0.8, fuse_score=True))
        self._offset = self._last_id
        self._votes = {}

    def _predict(self, frame):
        classes, imgsz = self.classes, self.imgsz
        if self.overhead:
            imgsz = min(imgsz, 512)      # vehicles are large in these views
            if 2 in classes:
                classes = [*classes, *OVERHEAD_LOOKALIKES]
        args = dict(conf=min(0.1, self.conf), iou=0.6, classes=classes,
                    agnostic_nms=True, verbose=False)
        try:
            return self.model.predict(frame, imgsz=imgsz, device=self.device,
                                      **args)[0]
        except RuntimeError as exc:
            if self.device == "cpu" or not any(
                    k in str(exc).lower() for k in ("cuda", "memory", "cudnn")):
                raise
            logger.warning("GPU unavailable (%s) -- continuing on CPU",
                           str(exc).splitlines()[0])
            self.device = "cpu"
            self.imgsz = min(self.imgsz, 640)
            self.model.predictor = None
            return self.model.predict(frame, imgsz=self.imgsz, device="cpu", **args)[0]

    def process(self, frame, ts):
        if self._tracker_conf != self.conf:
            self.reset()
        result = self._predict(frame)
        boxes = result.boxes.cpu().numpy()
        if self.overhead and len(boxes):
            h, w = frame.shape[:2]
            size = boxes.xywh[:, 2] * boxes.xywh[:, 3] / (w * h)
            boxes = boxes[(size > 0.01) & (size < 0.6)]
        tracks = self._tracker.update(boxes, frame)
        out, live = [], set()
        for row in tracks:
            x1, y1, x2, y2 = (float(v) for v in row[:4])
            tid = int(row[4]) + self._offset
            self._last_id = max(self._last_id, tid)
            live.add(tid)
            # majority vote stops the label flickering between car and truck
            votes = self._votes.setdefault(tid, Counter())
            seen = int(row[6])
            votes[2 if seen in OVERHEAD_LOOKALIKES else seen] += float(row[5])
            cid = votes.most_common(1)[0][0]
            out.append(TrackedObject(tid, x1, y1, x2, y2, float(row[5]), cid,
                                     result.names.get(cid, str(cid))))
        if len(self._votes) > 500:
            self._votes = {k: v for k, v in self._votes.items() if k in live}
        return out


def build_engine(config):
    """Prefer real AI detection; fall back to the demo engine on any failure.

    The fallback carries ``error`` so the dashboard can say plainly that the
    vehicles on screen are simulated.
    """
    try:
        engine = YoloEngine(config)
        logger.info("YOLO ready: %s on %s", engine.model_name, engine.device)
        return engine
    except Exception as exc:
        logger.warning("YOLO unavailable (%s) -- DEMO mode, vehicles are simulated", exc)
        engine = DemoEngine()
        engine.error = f"{type(exc).__name__}: {exc}"[:300]
        return engine
