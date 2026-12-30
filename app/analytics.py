"""Vehicle analytics: virtual-line counting and ground-plane speed."""
import math
from collections import deque


class LineCounter:
    """Counts each tracked vehicle once when its centre crosses the line.

    Positions survive short detection gaps, and a vehicle that jitters or
    stops on the line is never counted twice.
    """

    def __init__(self, line_y, max_gap=45):
        self.line_y = float(line_y)
        self.max_gap = int(max_gap)
        self._prev = {}          # track id -> (cy, last update tick)
        self._counted = {}       # track id -> last update tick
        self._tick = 0

    def update(self, objects):
        self._tick += 1
        events = []
        for o in objects:
            cy, tid = o.cy, o.track_id
            prev = self._prev.get(tid)
            self._prev[tid] = (cy, self._tick)
            if tid in self._counted:
                self._counted[tid] = self._tick
                continue
            if prev is None:
                continue
            if prev[0] < self.line_y <= cy:
                direction = "down"
            elif prev[0] > self.line_y >= cy:
                direction = "up"
            else:
                continue
            self._counted[tid] = self._tick
            events.append((tid, direction, o.cls_name))
        if self._tick % 100 == 0:
            old = self._tick - self.max_gap
            self._prev = {k: v for k, v in self._prev.items() if v[1] >= old}
            self._counted = {k: v for k, v in self._counted.items() if v >= old}
        return events

    def reset(self):
        self._prev.clear()
        self._counted.clear()


MAX_METRES_PER_ROW = 1.2


class SpeedEstimator:
    """Speed over a sliding window of road positions, smoothed per track.

    The bottom-centre of the box (where the tyres touch the road) is projected
    to the ground plane. Boxes cut off by the frame edge are skipped, because
    their edges stop moving with the vehicle. So are vehicles too far away to
    measure: there, a one-pixel wobble equals metres of road.
    """

    def __init__(self, calibrator, min_dt=0.35, max_kmph=250.0, smoothing=0.5,
                 window_s=1.0, frame_size=None, overhead=False):
        self.calib = calibrator
        self.min_dt = float(min_dt)
        self.max_kmph = float(max_kmph)
        self.smoothing = float(smoothing)
        self.window_s = float(window_s)
        self.frame_size = frame_size
        self.overhead = overhead     # large vehicles: follow whichever end is visible
        self._edge = {}
        self._hist = {}
        self._smooth = {}
        self._seen = {}

    def _clipped(self, o) -> bool:
        if not self.frame_size:
            return False
        w, h = self.frame_size
        return o.y1 <= 2 or o.y2 >= h - 3 or o.x1 <= 2 or o.x2 >= w - 3

    def update(self, objects, ts):
        """Returns {track_id: speed in km/h} for the given objects."""
        ground = getattr(self.calib, "to_ground", None)
        for o in objects:
            tid = o.track_id
            self._seen[tid] = ts
            row = o.y2
            if self._clipped(o):
                if not self.overhead or o.y1 <= 2:
                    if not (self.overhead and o.y2 < self.frame_size[1] - 3):
                        self._hist.pop(tid, None)
                        continue
                else:
                    row = o.y1
            if ground and self.calib.metres_per_row(row) > MAX_METRES_PER_ROW:
                self._hist.pop(tid, None)
                self._smooth.pop(tid, None)
                continue
            edge = row == o.y2
            if self._edge.get(tid, edge) != edge:
                self._hist.pop(tid, None)      # never mix the two ends
            self._edge[tid] = edge
            hist = self._hist.setdefault(tid, deque(maxlen=90))
            pos = ground(o.cx, row) if ground else (o.cx, o.cy)
            hist.append((ts, *pos, o.cy))
            while len(hist) > 2 and ts - hist[1][0] >= self.window_s:
                hist.popleft()
            t0, x0, y0, cy0 = hist[0]
            dt = ts - t0
            if dt < self.min_dt:
                continue
            dist = math.hypot(pos[0] - x0, pos[1] - y0)
            metres = dist if ground else self.calib.to_meters(dist, (o.cy + cy0) / 2.0)
            kmh = min(metres / dt * 3.6, self.max_kmph)
            prev = self._smooth.get(tid)
            self._smooth[tid] = kmh if prev is None else \
                self.smoothing * kmh + (1.0 - self.smoothing) * prev

        for tid in [t for t, seen in self._seen.items() if ts - seen > 5.0]:
            for d in (self._seen, self._hist, self._smooth, self._edge):
                d.pop(tid, None)
        return {o.track_id: round(self._smooth.get(o.track_id, 0.0), 2)
                for o in objects}

    def reset(self):
        for d in (self._seen, self._hist, self._smooth, self._edge):
            d.clear()
