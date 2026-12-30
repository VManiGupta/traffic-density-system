"""Adaptive two-approach traffic signal controller.

Cycles A(green) -> A(yellow) -> B(green) -> B(yellow) -> A ...
Approach A (the main road) gets adaptive green extension proportional to
current demand. Operators can override with manual states via the API.
"""

VALID_STATES = ("GREEN", "YELLOW", "RED")


class SignalController:
    def __init__(self, green_a=20.0, green_b=14.0, yellow=4.0, auto=True):
        self.green_a = float(green_a)
        self.green_b = float(green_b)
        self.yellow = float(yellow)
        self.phase = "A"
        self.sub = "green"
        self._phase_start = None
        self._manual = None  # {"A": state, "B": state} or None
        self.cycle = 0

    def set_auto(self) -> None:
        self._manual = None

    def set_manual(self, a: str, b: str) -> None:
        a, b = a.upper(), b.upper()
        if a not in VALID_STATES or b not in VALID_STATES:
            raise ValueError(f"states must be one of {VALID_STATES}")
        self._manual = {"A": a, "B": b}

    def _duration(self, demand: float) -> float:
        if self.sub == "yellow":
            return self.yellow
        base = self.green_a if self.phase == "A" else self.green_b
        if self.phase == "A":
            base += min(15.0, 0.8 * max(float(demand), 0.0))
        return base

    def update(self, ts: float, demand: float = 0) -> None:
        if self._phase_start is None:
            self._phase_start = ts
        if self._manual is not None:
            return  # manual override freezes the automatic cycle
        if ts - self._phase_start >= self._duration(demand):
            self._advance()
            self._phase_start = ts

    def _advance(self) -> None:
        if self.sub == "green":
            self.sub = "yellow"
        else:
            self.sub = "green"
            if self.phase == "A":
                self.phase = "B"
            else:
                self.phase = "A"
                self.cycle += 1

    def approach_state(self, phase: str) -> str:
        if self._manual is not None:
            return self._manual.get(phase, "RED")
        if self.phase == phase:
            return "GREEN" if self.sub == "green" else "YELLOW"
        return "RED"

    def approach_state_dict(self) -> dict:
        return {"A": self.approach_state("A"), "B": self.approach_state("B")}

    def state(self) -> dict:
        return {
            "mode": "manual" if self._manual is not None else "auto",
            "phase": self.phase,
            "approach_A": self.approach_state("A"),
            "approach_B": self.approach_state("B"),
            "cycle": self.cycle,
        }