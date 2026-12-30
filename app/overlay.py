"""Draws detections onto the video: corner-bracket boxes, labels, motion
trails, and the counting line. Everything scales with the frame size, and
status information (density, signals) lives in the dashboard, not the video."""
import time
from collections import deque

import cv2
import numpy as np

# BGR, matched to the class colours used by the dashboard
CLASS_COLORS = {
    2: (232, 190, 86),    # car - sky
    3: (190, 130, 240),   # motorcycle - pink
    5: (120, 214, 120),   # bus - green
    7: (90, 165, 255),    # truck - orange
}
DEFAULT_COLOR = (210, 210, 210)
ALERT = (70, 70, 240)
LINE = (60, 200, 250)
INK = (24, 20, 18)
FONT = cv2.FONT_HERSHEY_DUPLEX


class FrameOverlay:
    def __init__(self, line_y=None):
        self.line_y = line_y
        self.show_labels = True
        self.show_trails = True
        self._trails = {}
        self._alerts = {}        # track id -> time the alert ends
        self._line_flash = 0.0

    def reset(self):
        self._trails.clear()
        self._alerts.clear()

    def alert(self, track_id):
        self._alerts[track_id] = time.monotonic() + 3.0

    def crossed(self):
        self._line_flash = time.monotonic() + 0.25

    def draw(self, frame, objects, mode="yolo"):
        h, w = frame.shape[:2]
        now = time.monotonic()
        k = max(w / 1280.0, 0.5)
        thick = max(1, round(2 * k))

        self._draw_trails(frame, objects, thick)
        if self.line_y is not None:
            self._count_line(frame, int(self.line_y), k, now < self._line_flash)

        tint = [o for o in objects]
        for o in tint:
            color = self._color(o, now)
            x1, y1 = max(int(o.x1), 0), max(int(o.y1), 0)
            x2, y2 = min(int(o.x2), w - 1), min(int(o.y2), h - 1)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            roi = frame[y1:y2, x1:x2]
            cv2.addWeighted(roi, 0.88, np.full_like(roi, color), 0.12, 0, dst=roi)
            self._brackets(frame, x1, y1, x2, y2, color, thick)
        if self.show_labels:
            for o in objects:
                self._label(frame, o, self._color(o, now), k)

        if mode == "demo":
            self._chip(frame, "SIMULATED TRAFFIC - not real detection",
                       int(12 * k), h - int(14 * k), LINE, 0.6 * k)
        self._alerts = {t: e for t, e in self._alerts.items() if e > now}
        return frame

    def _color(self, o, now):
        if self._alerts.get(o.track_id, 0) > now:
            return ALERT
        return CLASS_COLORS.get(o.cls_id, DEFAULT_COLOR)

    def _draw_trails(self, frame, objects, thick):
        live = set()
        for o in objects:
            live.add(o.track_id)
            self._trails.setdefault(o.track_id, deque(maxlen=24)).append(
                (int(o.cx), int(o.y2)))
        self._trails = {t: p for t, p in self._trails.items() if t in live}
        if not self.show_trails:
            return
        for o in objects:
            pts = self._trails[o.track_id]
            if len(pts) > 2:
                color = CLASS_COLORS.get(o.cls_id, DEFAULT_COLOR)
                cv2.polylines(frame, [np.array(pts, np.int32)], False, color,
                              thick, cv2.LINE_AA)

    @staticmethod
    def _brackets(frame, x1, y1, x2, y2, color, t):
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        n = max(6, min(x2 - x1, y2 - y1) // 4)
        for x, y, dx, dy in ((x1, y1, n, n), (x2, y1, -n, n),
                             (x1, y2, n, -n), (x2, y2, -n, -n)):
            cv2.line(frame, (x, y), (x + dx, y), color, t + 1, cv2.LINE_AA)
            cv2.line(frame, (x, y), (x, y + dy), color, t + 1, cv2.LINE_AA)

    def _label(self, frame, o, color, k):
        # tiny, distant vehicles get no label: it would hide the vehicle
        if o.x2 - o.x1 < 26 * k:
            return
        text = o.cls_name.capitalize()
        if o.speed_kmph > 1:
            text += f"  {o.speed_kmph:.0f} km/h"
        self._chip(frame, text, int(o.x1), int(o.y1) - 3, color, 0.5 * k)

    @staticmethod
    def _chip(frame, text, x, y, color, scale):
        h, w = frame.shape[:2]
        scale = max(scale, 0.36)
        (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
        pad = max(3, int(th * 0.45))
        x = int(min(max(x, 0), max(w - tw - 2 * pad, 0)))
        y = int(min(max(y, th + 2 * pad), h - 1))
        cv2.rectangle(frame, (x, y - th - 2 * pad), (x + tw + 2 * pad, y), color, -1)
        cv2.putText(frame, text, (x + pad, y - pad), FONT, scale, INK, 1, cv2.LINE_AA)

    @staticmethod
    def _count_line(frame, y, k, flash):
        w = frame.shape[1]
        color = (255, 255, 255) if flash else LINE
        dash, gap, t = int(34 * k), int(22 * k), max(2, round((5 if flash else 3) * k))
        for x in range(0, w, dash + gap):
            cv2.line(frame, (x, y), (min(x + dash, w), y), color, t)
