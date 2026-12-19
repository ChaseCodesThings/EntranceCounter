"""Zone-based entry/exit counting, kept separate from the UI so it can be tested and evaluated.

Two horizontal tripwires split the frame into three zones (top to bottom):
    OUTSIDE  (above the door line)
    BETWEEN  (between the two lines: the doorway itself)
    INSIDE   (below the room line)

A person is placed by the bottom edge of their box (their feet). Crossing from OUTSIDE to
INSIDE counts an entry and from INSIDE to OUTSIDE counts an exit, based on the last side
each person fully stood on. Someone who lingers in the doorway, or steps into it and turns
back, is never counted; a per-person cooldown stops one person from being counted twice
while jittering across a line.
"""
from __future__ import annotations

from dataclasses import dataclass, field

OUTSIDE, BETWEEN, INSIDE = "OUTSIDE", "BETWEEN", "INSIDE"


@dataclass
class ZoneCounter:
    door_pct: float = 0.40          # door line, as a fraction of frame height from the top
    gap_pct: float = 0.10           # fixed gap to the room line
    cooldown_s: float = 3.0         # no double counts for the same person within this window
    entered: int = 0
    exited: int = 0
    _zone: dict = field(default_factory=dict)
    _side: dict = field(default_factory=dict)   # last definite side per person
    _last_entry: dict = field(default_factory=dict)
    _last_exit: dict = field(default_factory=dict)

    @property
    def room_pct(self) -> float:
        return min(self.door_pct + self.gap_pct, 1.0)

    def lines(self, height: int) -> tuple[int, int]:
        return int(height * self.door_pct), int(height * self.room_pct)

    def zone_of(self, feet_y: float, height: int) -> str:
        door_y, room_y = self.lines(height)
        if feet_y < door_y:
            return OUTSIDE
        if feet_y < room_y:
            return BETWEEN
        return INSIDE

    def update(self, track_id: int, feet_y: float, height: int, t: float) -> str | None:
        """Record one person's position at time t (seconds). Returns "ENTRY", "EXIT" or None.

        Each person's last *definite* side (OUTSIDE or INSIDE) is remembered. A count happens
        only when they reach the opposite side, so stepping into the doorway and turning back
        is never counted. Someone first seen in the doorway has no known side yet; whichever
        side they step out to is counted once.
        """
        curr = self.zone_of(feet_y, height)
        self._zone[track_id] = curr
        if curr == BETWEEN:
            self._side.setdefault(track_id, BETWEEN)  # first seen in the doorway: side unknown
            return None
        prev = self._side.get(track_id)
        self._side[track_id] = curr
        if prev is None or prev == curr:  # first sighting on a side, or no change of side
            return None
        if curr == INSIDE:
            if t - self._last_entry.get(track_id, -1e9) > self.cooldown_s:
                self._last_entry[track_id] = t
                self.entered += 1
                return "ENTRY"
        else:
            if t - self._last_exit.get(track_id, -1e9) > self.cooldown_s:
                self._last_exit[track_id] = t
                self.exited += 1
                return "EXIT"
        return None


def feet_y(xyxy) -> float:
    """Bottom edge of a bounding box (x1, y1, x2, y2)."""
    return float(xyxy[3])
