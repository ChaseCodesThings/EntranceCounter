"""Counting strategies compared in compare.py. Each takes per-frame tracks and returns (entries, exits).

tracks: list of frames; each frame is a list of (track_id, class_id, feet_y). height: frame height.
"""
from counting import ZoneCounter, BETWEEN, INSIDE, OUTSIDE


def single_line(tracks, height, fps, line_pct=0.45):
    """Generic approach: one line; count any crossing of it."""
    line = height * line_pct
    side, entered, exited = {}, 0, 0
    for frame in tracks:
        for tid, _, y in frame:
            s = "in" if y >= line else "out"
            prev = side.get(tid)
            side[tid] = s
            if prev and prev != s:
                if s == "in":
                    entered += 1
                else:
                    exited += 1
    return entered, exited


def zones_original(tracks, height, fps, door_pct=0.40, gap=0.10, cooldown=3.0):
    """Three zones as originally built: OUTSIDE/BETWEEN -> INSIDE is an entry,
    INSIDE/BETWEEN -> OUTSIDE is an exit, with a 3-second per-person cooldown."""
    door, room = height * door_pct, height * (door_pct + gap)
    zone, last_in, last_out, entered, exited = {}, {}, {}, 0, 0
    for i, frame in enumerate(tracks):
        t = i / fps
        for tid, _, y in frame:
            cur = OUTSIDE if y < door else (BETWEEN if y < room else INSIDE)
            prev = zone.get(tid)
            zone[tid] = cur
            if prev in (OUTSIDE, BETWEEN) and cur == INSIDE and t - last_in.get(tid, -1e9) > cooldown:
                entered += 1; last_in[tid] = t
            elif prev in (INSIDE, BETWEEN) and cur == OUTSIDE and t - last_out.get(tid, -1e9) > cooldown:
                exited += 1; last_out[tid] = t
    return entered, exited


def zones_fixed(tracks, height, fps, door_pct=0.40, gap=0.10, cooldown=3.0):
    """Three zones with the doorway fix: count only when a person ends up on the opposite side."""
    c = ZoneCounter(door_pct=door_pct, gap_pct=gap, cooldown_s=cooldown)
    for i, frame in enumerate(tracks):
        for tid, _, y in frame:
            c.update(tid, y, height, i / fps)
    return c.entered, c.exited


STRATEGIES = {"single line": single_line, "three zones (original)": zones_original,
              "three zones (with fix)": zones_fixed}
