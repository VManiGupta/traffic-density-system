"""Resilient video source for files, webcams and RTSP/HTTP streams.

Files are played back on their own clock: every frame carries its *media*
timestamp, so speeds stay correct even if processing is slower or faster than
real time. Live sources are read on a helper thread that keeps only the newest
frame, so latency never builds up.
"""
import logging
import os
import threading
import time

import cv2

logger = logging.getLogger("camera")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class VideoSource:
    def __init__(self, source, reopen_after: int = 15):
        self.source = self._parse(source)
        self.is_file = isinstance(self.source, str) and os.path.isfile(self.source)
        self.reopen_after = int(reopen_after)
        self.cap = None
        self.fps = 0.0
        self.loops = 0
        self.looped = False      # True on the first frame after a rewind
        self._index = 0          # frames consumed since start of the file
        self._time_base = 0.0    # media time accumulated by finished loops
        self._wall0 = None
        self._failures = 0
        self._warned = False
        self._lock = threading.Lock()
        self._latest = None
        self._thread = None
        self._closing = threading.Event()

    @staticmethod
    def _parse(source):
        """"0", "1" ... are webcams; relative paths resolve to the project."""
        s = str(source).strip()
        if s.isdigit():
            return int(s)
        if "://" not in s:
            s = os.path.expanduser(s)
            if not os.path.isabs(s) and not os.path.exists(s):
                s = os.path.join(BASE_DIR, s)
        return s

    def open(self) -> bool:
        try:
            if self.cap is not None:
                self.cap.release()
            self.cap = cv2.VideoCapture(self.source)
            if not self.cap.isOpened():
                if not self._warned:
                    self._warned = True
                    logger.warning("cannot open %r (will keep retrying)", self.source)
                return False
            self._warned = False
            fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0)
            self.fps = fps if 1.0 <= fps <= 240.0 else 25.0
            self._index = 0
            self._wall0 = None
            return True
        except Exception:
            logger.exception("failed to open %r", self.source)
            self.cap = None
            return False

    def read(self, target_fps: float = 30.0):
        """Return ``(frame, timestamp)`` or ``None`` when nothing is available."""
        self.looped = False
        if self.is_file:
            return self._read_file(target_fps)
        return self._read_live(target_fps)

    # ------------------------------------------------------------- files
    def _read_file(self, target_fps):
        if self.cap is None or not self.cap.isOpened():
            if not self.open():
                return None
        now = time.monotonic()
        if self._wall0 is None:
            self._wall0 = now - self._index / self.fps
        # frames to advance: honour the FPS cap, and skip ahead when behind
        step = max(1, round(self.fps / max(target_fps, 1.0)))
        due = int((now - self._wall0) * self.fps)
        behind = due - self._index
        if behind > self.fps:            # stalled > 1 s: re-sync, don't race
            self._wall0 = now - self._index / self.fps
        elif behind > step:
            step = behind
        for _ in range(step - 1):
            if not self.cap.grab():
                break
            self._index += 1
        ok, frame = self.cap.read()
        if not ok or frame is None:
            if self._index == 0:         # unreadable file: avoid a tight loop
                return None
            self._time_base += self._index / self.fps + 1.0
            self.loops += 1
            if not self.open():
                return None
            self.looped = True
            self._wall0 = time.monotonic()
            ok, frame = self.cap.read()
            if not ok or frame is None:
                return None
        ts = self._time_base + self._index / self.fps
        wait = self._wall0 + self._index / self.fps - time.monotonic()
        self._index += 1
        if wait > 0:
            time.sleep(min(wait, 0.5))
        return frame, ts

    # -------------------------------------------------------------- live
    def _read_live(self, target_fps):
        if self._thread is None:
            self._thread = threading.Thread(target=self._grab_loop, daemon=True,
                                            name="camera-grabber")
            self._thread.start()
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not self._closing.is_set():
            with self._lock:
                item, self._latest = self._latest, None
            if item is not None:
                return item
            time.sleep(0.004)
        return None

    def _grab_loop(self):
        while not self._closing.is_set():
            if self.cap is None or not self.cap.isOpened():
                if not self.open():
                    self._closing.wait(2.0)
                    continue
            ok, frame = self.cap.read()
            if not ok or frame is None:
                self._failures += 1
                if self._failures >= self.reopen_after:
                    logger.info("reconnecting to %r", self.source)
                    self._failures = 0
                    self.open()
                self._closing.wait(0.1)
                continue
            self._failures = 0
            with self._lock:
                self._latest = (frame, time.monotonic())
        if self.cap is not None:
            self.cap.release()

    def release(self) -> None:
        self._closing.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)   # the grabber owns the capture
        elif self.cap is not None:
            self.cap.release()
        self.cap = None
