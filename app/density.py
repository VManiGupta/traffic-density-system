"""Density estimation with a sliding-window majority vote.

Each frame is classified LOW / MEDIUM / HIGH from the number of vehicles in
the scene. The published density is the majority verdict over the last
``window`` frames (default 15, per the project spec) so a single noisy frame
cannot flip the result.
"""
from collections import Counter, deque

LEVELS = ("LOW", "MEDIUM", "HIGH")


class DensityEstimator:
    def __init__(self, window=15, low_max=8, high_min=18):
        window = int(window)
        if window < 1:
            raise ValueError("window must be >= 1")
        low_max = int(low_max)
        high_min = int(high_min)
        if high_min <= low_max:
            high_min = low_max + 1  # keep thresholds sane
        self.window = window
        self.low_max = low_max
        self.high_min = high_min
        self._votes = deque(maxlen=window)
        self._stable = "UNKNOWN"

    def classify(self, count: int) -> str:
        if count <= self.low_max:
            return "LOW"
        if count >= self.high_min:
            return "HIGH"
        return "MEDIUM"

    def set_window(self, window: int) -> None:
        window = int(window)
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self._votes = deque(self._votes, maxlen=window)

    def update(self, count: int) -> str:
        vote = self.classify(count)
        self._votes.append(vote)

        tally = Counter(self._votes)
        best = max(tally.values())
        candidates = [lvl for lvl in LEVELS if tally.get(lvl, 0) == best]
        if len(candidates) > 1:
            # deterministic tie-break: prefer the most recent frame's verdict
            last = self._votes[-1]
            stable = last if last in candidates else candidates[0]
        else:
            stable = candidates[0]

        self._stable = stable
        return stable

    @property
    def value(self) -> str:
        return self._stable