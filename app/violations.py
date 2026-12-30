"""Rule-based traffic violation detection.

Rules
-----
OVERSPEED   tracked speed exceeds the configured limit (cooldown per track)
WRONG_WAY   one-way roads: net movement against the expected direction.
            two-way roads: movement against the flow *learned* for that part
            of the road from earlier vehicles (once per track)
RED_LIGHT   a vehicle crosses the counting line while its approach is RED
            (once per track). The signal is simulated, so only enable this
            when the camera really watches the controlled junction.
"""
import math
import time
from collections import defaultdict


class FlowMap:
    """Learns the usual direction of travel for each cell of the image."""

    def __init__(self, width, height, cols=16, rows=9, min_tracks=6):
        self.cw, self.ch = width / cols, height / rows
        self.min_tracks = min_tracks
        self.cells = {}          # cell -> [sum_dx, sum_dy, {track ids}]

    def _cell(self, x, y):
        return int(x // self.cw), int(y // self.ch)

    def against(self, x, y, ux, uy) -> bool:
        c = self.cells.get(self._cell(x, y))
        if c is None or len(c[2]) < self.min_tracks:
            return False
        n, mag = len(c[2]), math.hypot(c[0], c[1])
        if mag / n < 0.8:        # mixed directions here: no clear rule
            return False
        return (c[0] * ux + c[1] * uy) / mag < -0.7

    def learn(self, x, y, ux, uy, tid):
        c = self.cells.setdefault(self._cell(x, y), [0.0, 0.0, set()])
        if tid not in c[2] and len(c[2]) < 5000:
            c[0] += ux
            c[1] += uy
            c[2].add(tid)


class ViolationEngine:
    def __init__(self, speed_limit_kmph=60.0, expected_direction="down",
                 enabled=None, frame_height=720.0, cooldown_s=15.0,
                 wrong_way_px_frac=0.12, flow_mode="one_way",
                 frame_width=1280.0, overspeed_frames=1, tolerance=0.0):
        self.speed_limit = float(speed_limit_kmph)
        self.expected_direction = expected_direction \
            if expected_direction in ("down", "up") else "down"
        self.enabled = {"overspeed": True, "wrong_way": True, "red_light": True}
        if enabled:
            for k in self.enabled:
                if k in enabled:
                    self.enabled[k] = bool(enabled[k])
        self.frame_height = float(frame_height)
        self.cooldown_s = float(cooldown_s)
        self.wrong_way_px = self.frame_height * float(wrong_way_px_frac)

        self.flow_mode = flow_mode
        self.tolerance = float(tolerance)    # margin for measurement error
        self.overspeed_frames = max(1, int(overspeed_frames))
        self.flow = FlowMap(float(frame_width), self.frame_height)
        self._over = defaultdict(int)
        self._anchor = {}        # track -> last position used for flow
        self._against = defaultdict(int)
        self._last_seen = {}
        self._last_pos = {}
        self._drift = defaultdict(float)
        self._cooldown = {}
        self._fired = set()

    # -- helpers --------------------------------------------------------
    def _allowed(self, key, ts) -> bool:
        last = self._cooldown.get(key)
        return last is None or (ts - last) >= self.cooldown_s

    def _mark(self, key, ts) -> None:
        self._cooldown[key] = ts

    @staticmethod
    def _now_str():
        return time.strftime("%H:%M:%S")

    # -- main entry -------------------------------------------------------
    def update(self, objects, ts, speeds, crossings, signal_states):
        """Returns a list of new violation dicts detected this frame."""
        new = []

        if self.enabled["overspeed"]:
            for o in objects:
                sp = speeds.get(o.track_id)
                if sp is None or sp <= self.speed_limit * (1 + self.tolerance):
                    self._over[o.track_id] = 0
                    continue
                self._over[o.track_id] += 1
                if self._over[o.track_id] < self.overspeed_frames:
                    continue
                key = (o.track_id, "overspeed")
                if not self._allowed(key, ts):
                    continue
                self._fired.add(key)
                self._mark(key, ts)
                new.append({
                    "type": "OVERSPEED",
                    "track_id": o.track_id,
                    "speed_kmph": round(float(sp), 1),
                    "limit_kmph": round(self.speed_limit, 1),
                    "time": self._now_str(),
                    "detail": f"{o.cls_name} #{o.track_id} at {sp:.0f} km/h",
                })

        if self.flow_mode == "two_way":
            new.extend(self._two_way(objects, ts, speeds))
        elif self.enabled["wrong_way"]:
            expected_sign = 1 if self.expected_direction == "down" else -1
            jump = self.frame_height * 0.2
            for o in objects:
                tid = o.track_id
                prev = self._last_pos.get(tid)
                self._last_pos[tid] = o.cy
                if prev is None:
                    continue
                dy = o.cy - prev
                if abs(dy) > jump:  # identity jump / re-acquisition: reset
                    self._drift[tid] = 0.0
                self._drift[tid] += dy
                key = (tid, "wrong_way")
                if (key not in self._fired and self._allowed(key, ts)
                        and abs(self._drift[tid]) >= self.wrong_way_px
                        and self._drift[tid] * expected_sign < 0):
                    self._fired.add(key)
                    self._mark(key, ts)
                    self._drift[tid] = 0.0
                    new.append({
                        "type": "WRONG_WAY",
                        "track_id": tid,
                        "speed_kmph": round(float(speeds.get(tid, 0.0)), 1),
                        "limit_kmph": round(self.speed_limit, 1),
                        "time": self._now_str(),
                        "detail": f"{o.cls_name} #{tid} moving against expected flow",
                    })

        if self.enabled["red_light"]:
            for (tid, dirn, cls_name) in crossings:
                approach = "A" if (dirn == self.expected_direction) else "B"
                state = signal_states.get(approach, "RED")
                if state != "RED":
                    continue
                key = (tid, "red_light")
                if key in self._fired or not self._allowed(key, ts):
                    continue
                self._fired.add(key)
                self._mark(key, ts)
                new.append({
                    "type": "RED_LIGHT",
                    "track_id": tid,
                    "speed_kmph": 0.0,
                    "limit_kmph": round(self.speed_limit, 1),
                    "time": self._now_str(),
                    "detail": f"{cls_name} #{tid} entered on red (approach {approach})",
                })

        for o in objects:
            self._last_seen[o.track_id] = ts
        if len(self._last_seen) > 500:
            self._prune(ts)
        return new

    def _two_way(self, objects, ts, speeds):
        """Flag vehicles that keep moving against the learned lane flow."""
        new = []
        step = self.frame_height * 0.05
        for o in objects:
            tid = o.track_id
            ax, ay = self._anchor.setdefault(tid, (o.cx, o.cy))
            dx, dy = o.cx - ax, o.cy - ay
            dist = math.hypot(dx, dy)
            if dist < step:
                continue
            self._anchor[tid] = (o.cx, o.cy)
            if dist > step * 5:      # identity jump
                continue
            ux, uy = dx / dist, dy / dist
            if self.flow.against(ax, ay, ux, uy):
                self._against[tid] += 1
            else:
                self._against[tid] = 0
                self.flow.learn(ax, ay, ux, uy, tid)
            key = (tid, "wrong_way")
            if (self.enabled["wrong_way"] and self._against[tid] >= 3
                    and key not in self._fired):
                self._fired.add(key)
                new.append({
                    "type": "WRONG_WAY",
                    "track_id": tid,
                    "speed_kmph": round(float(speeds.get(tid, 0.0)), 1),
                    "limit_kmph": round(self.speed_limit, 1),
                    "time": self._now_str(),
                    "detail": f"{o.cls_name} #{tid} moving against lane flow",
                })
        return new

    def _prune(self, ts):
        gone = {t for t, seen in self._last_seen.items() if ts - seen > 60.0}
        for d in (self._last_seen, self._last_pos, self._drift, self._over,
                  self._anchor, self._against):
            for t in gone:
                d.pop(t, None)
        self._fired = {k for k in self._fired if k[0] not in gone}
        self._cooldown = {k: v for k, v in self._cooldown.items() if k[0] not in gone}