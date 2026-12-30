"""Shared data types used across the pipeline."""
from dataclasses import dataclass


@dataclass
class Detection:
    """A raw per-frame detection produced by the detector."""
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls_id: int
    cls_name: str


@dataclass
class TrackedObject:
    """A detection bound to a persistent track identity."""
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls_id: int
    cls_name: str
    speed_kmph: float = 0.0

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0