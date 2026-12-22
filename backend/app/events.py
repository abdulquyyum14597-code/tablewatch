"""Turns tracked boxes into events: time at a table, wait for staff, visits, entries.

Plain functions with no video or AI. A box is (t, tid, x1, y1, x2, y2) with coordinates from 0 to 1.
Table times ask "is any customer here?" and do not follow one person, so a lost track ID does not break them.
"""

from bisect import bisect_left, bisect_right
from collections import defaultdict

GAP_S = 6.0  # people hidden for less than this are still there
MIN_SEATED_S = 8.0  # shorter stays are people who walk past
MIN_SERVICE_S = 2.0  # staff who pass a table for less than this did not serve it
MIN_AWAY_S = 2.0  # someone who leaves a doorway for less than this did not come in
DOORSTEP = 0.15  # of a person's height; 0.1, 0.15 and 0.2 score 0.74, 0.81 and 0.74 on the tuning clips
JOIN_S = 3.0  # a track that starts this soon after another one ended nearby can be the same person
WHOLE_S = 1.5  # how far around a moment to look for a person's full height
MIN_TRACK_S = 1.0  # shorter tracks are mostly false detections


def inside(x: float, y: float, poly: list) -> bool:
    hit, j = False, len(poly) - 1
    for i in range(len(poly)):
        (xi, yi), (xj, yj) = poly[i], poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            hit = not hit
        j = i
    return hit


def anchor(box: tuple) -> tuple[float, float]:
    """The point that says where a person is: just above the bottom centre of the box."""
    _, _, x1, y1, x2, y2 = box
    return (x1 + x2) / 2, y2 - 0.1 * (y2 - y1)


def intervals(times: list[float], gap: float, min_len: float) -> list[tuple[float, float]]:
    """Joins times into (start, end) spans. Ignores gaps up to `gap` and drops spans under `min_len`."""
    out: list[list[float]] = []
    for t in sorted(set(times)):
        if out and t - out[-1][1] <= gap:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [(a, b) for a, b in out if b - a >= min_len]


def by_track(boxes: list[tuple]) -> dict[int, list[tuple]]:
    tracks = defaultdict(list)
    for b in boxes:
        tracks[b[1]].append(b)
    return {k: v for k, v in tracks.items() if v[-1][0] - v[0][0] >= MIN_TRACK_S}


def join_tracks(boxes: list[tuple], clothing: dict[int, list[float]]) -> dict[int, int]:
    """{track: the earlier track it continues}, for people the tracker lost for a moment.

    Joins two tracks if place, size and clothes fit, best fit first. Each track is continued at most once.
    """
    tracks = by_track(boxes)
    fits = []
    for a, first in tracks.items():
        for b, second in tracks.items():
            wait = second[0][0] - first[-1][0]
            if not 0 < wait <= JOIN_S or a not in clothing or b not in clothing:
                continue
            (ax, ay), (bx, by), tall = anchor(first[-1]), anchor(second[0]), first[-1][5] - first[-1][3]
            moved = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 / tall  # in body heights
            size = (second[0][5] - second[0][3]) / tall
            alike = sum(map(min, clothing[a], clothing[b]))
            if moved <= 0.25 + 0.25 * wait and 0.6 <= size <= 1.6 and alike >= 0.5:
                fits.append((moved + (1 - alike), a, b))
    earlier, used = {}, set()
    for _, a, b in sorted(fits):
        if a not in used and b not in earlier:
            used.add(a)
            earlier[b] = a

    def root(t):
        while t in earlier:
            t = earlier[t]
        return t

    return {t: root(t) for t in tracks}


def steady(boxes: list[tuple]) -> list[tuple]:
    """Without the very short tracks."""
    keep = by_track(boxes)
    return [b for b in boxes if b[1] in keep]


def table_events(boxes: list[tuple], staff: set[int], poly: list) -> list[dict]:
    here = [b for b in boxes if inside(*anchor(b), poly)]
    guests = [b for b in here if b[1] not in staff]
    visits = intervals([b[0] for b in here if b[1] in staff], 2.0, MIN_SERVICE_S)
    out = []
    for start, end in intervals([b[0] for b in guests], GAP_S, MIN_SEATED_S):
        served = next((max(a, start) for a, b in visits if min(b, end) - max(a, start) >= MIN_SERVICE_S), None)
        per_t = defaultdict(int)
        for b in guests:
            if start <= b[0] <= end:
                per_t[b[0]] += 1
        out.append(
            {
                "start": start,
                "end": end,
                "served_at": served,
                "wait_s": None if served is None else served - start,
                "most_guests": max(per_t.values()),
            }
        )
    return out


def counter_events(boxes: list[tuple], staff: set[int], poly: list) -> list[dict]:
    """Each customer's stay at the counter."""
    out = []
    for tid, bs in by_track(boxes).items():
        if tid in staff:
            continue
        times = [b[0] for b in bs if inside(*anchor(b), poly)]
        out += [{"person": tid, "start": a, "end": b, "stay_s": b - a} for a, b in intervals(times, GAP_S, 5.0)]
    return sorted(out, key=lambda e: e["start"])


def whole_boxes(track: list[tuple]) -> list[tuple]:
    """Boxes stretched down to the person's usual height near that time, for legs hidden behind a table."""
    times = [b[0] for b in track]
    out = []
    for b in track:
        near = track[bisect_left(times, b[0] - WHOLE_S) : bisect_right(times, b[0] + WHOLE_S)]
        tall = sorted(n[5] - n[3] for n in near)[int(len(near) * 0.8)]
        out.append((*b[:5], max(b[5], b[3] + tall)))
    return out


def door_events(boxes: list[tuple], staff: set[int], poly: list) -> list[dict]:
    """The area is everything beyond the doorstep. A track that starts there and moves into the room is an entry.
    A track that ends there after being in the room is an exit.

    Only the start and end count, so a person who paces in front of the door does not. The tracker often gives people
    a new number as they step through a glass door, so a start just inside the doorstep counts too.
    """
    if not boxes:
        return []
    first, last = min(b[0] for b in boxes), max(b[0] for b in boxes)
    out = []
    for tid, bs in by_track(boxes).items():
        if tid in staff:
            continue
        bs = whole_boxes(bs)
        stays = intervals([b[0] for b in bs if not inside(*anchor(b), poly)], 3.0, MIN_AWAY_S)
        if not stays:
            continue
        # someone near the door when the video starts or stops did not just come in or go out
        if at_door(bs[0], poly, near=bs[0][0] > first + 1):
            out.append({"person": tid, "type": "entry", "t": stays[0][0]})
        if at_door(bs[-1], poly, near=bs[-1][0] < last - 1):
            out.append({"person": tid, "type": "exit", "t": stays[-1][1]})
    return sorted(out, key=lambda e: e["t"])


def at_door(box: tuple, poly: list, near: bool) -> bool:
    """Feet beyond the doorstep or, with `near`, less than a small step in front of it."""
    x, y = anchor(box)
    return inside(x, y, poly) or (near and inside(x, y - DOORSTEP * (box[5] - box[3]), poly))


def zone_events(boxes: list[tuple], staff: set[int], zone: dict) -> list[dict]:
    rule = {"table": table_events, "counter": counter_events, "door": door_events}[zone["kind"]]
    return rule(boxes, staff, zone["poly"])


def people_count(boxes: list[tuple], ids: set[int], start: float, end: float, step: float = 0.2) -> dict:
    """Peak is reliable. The number of different people is an upper estimate: a lost track counts twice."""
    per_t, seen = defaultdict(int), set()
    looks = max(round((end - start) / step), len({b[0] for b in boxes if start <= b[0] <= end}), 1)
    for b in boxes:
        if b[1] in ids and start <= b[0] <= end:
            per_t[b[0]] += 1
            seen.add(b[1])
    peak_t = max(per_t, key=per_t.get) if per_t else start
    return {
        "peak": per_t.get(peak_t, 0),
        "peak_t": peak_t,
        "average": round(sum(per_t.values()) / looks, 1),
        "tracks": len(seen),
    }


def same_clothes(h: list[float], ref: list[float]) -> bool:
    """Compares strong colours only, because black, grey, wood and skin are on everyone.

    A plain dark uniform has too little colour for that, so it needs a near-exact match.
    Measured on both tuning clips: clear views of the server score 0.71 or more, every guest 0.32 or less.
    """
    colour = [i for i in range(36) if i not in (0, 3)]  # 0 and 3 are the weak reds of skin and wood
    share = sum(ref[i] for i in colour)
    if share < 0.25:
        return sum(map(min, h, ref)) >= 0.85
    return sum(min(h[i], ref[i]) for i in colour) / share >= 0.5


def staff_ids(clothing: dict[int, list[float]], picked: list[int], manual: dict[int, str]) -> set[int]:
    """People dressed like the staff the user picked. A manual choice always wins."""
    refs = [clothing[p] for p in picked if clothing.get(p)]
    out = {tid for tid, h in clothing.items() if h and any(same_clothes(h, r) for r in refs)} | set(picked)
    out |= {t for t, role in manual.items() if role == "staff"}
    return out - {t for t, role in manual.items() if role == "customer"}
