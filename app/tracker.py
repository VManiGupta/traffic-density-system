"""Multi-object tracking.

Primary path: Ultralytics YOLOv8 ``model.track()`` with ByteTrack (see
app/detector.py). This module provides a dependency-free IoU tracker used by
the demo/fallback engine so the whole system stays functional -- and testable
-- even without torch/ultralytics installed.
"""
from .types import TrackedObject


def iou(box_a, box_b) -> float:
    """Intersection-over-union of two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class _TrackState:
    __slots__ = ("track_id", "detection", "misses")

    def __init__(self, track_id: int, detection):
        self.track_id = track_id
        self.detection = detection
        self.misses = 0


class IoUTracker:
    """Greedy IoU-match tracker with configurable track lifetime."""

    def __init__(self, max_age=20, iou_threshold=0.3):
        self.max_age = int(max_age)
        self.iou_threshold = float(iou_threshold)
        self._tracks = []
        self._next_id = 1

    def update(self, detections, ts=None):
        """Consume raw :class:`Detection` objects, return tracked objects."""
        pairs = []
        for ti, tr in enumerate(self._tracks):
            d = tr.detection
            tb = (d.x1, d.y1, d.x2, d.y2)
            for di, det in enumerate(detections):
                v = iou(tb, (det.x1, det.y1, det.x2, det.y2))
                if v >= self.iou_threshold:
                    pairs.append((v, ti, di))
        pairs.sort(key=lambda p: -p[0])

        used_t, used_d = set(), set()
        for _v, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            self._tracks[ti].detection = detections[di]
            self._tracks[ti].misses = 0

        for ti, tr in enumerate(self._tracks):
            if ti not in used_t:
                tr.misses += 1

        self._tracks = [tr for tr in self._tracks if tr.misses <= self.max_age]

        for di, det in enumerate(detections):
            if di not in used_d:
                self._tracks.append(_TrackState(self._next_id, det))
                self._next_id += 1

        out = []
        for tr in self._tracks:
            if tr.misses > 0:
                continue
            d = tr.detection
            out.append(TrackedObject(
                track_id=tr.track_id, x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2,
                conf=d.conf, cls_id=d.cls_id, cls_name=d.cls_name))
        return out