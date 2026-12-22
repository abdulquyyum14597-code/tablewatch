"""Door, counter and counting scores on the coffee clips, against the official MEVA labels and hand counts."""

import ast
import json
from pathlib import Path

import numpy as np

from app import events, store
from app.tools import Scene

HERE = Path(__file__).parent
FPS, W, H = 30, 1920, 1072  # of the original MEVA video, which the labels use
TOLERANCE_S = 2.0  # an event counts from 2 s before the label starts to 2 s after it ends
MIN_IOU = 0.3  # and the app's person must overlap the labelled person
KINDS = {"person_enters_scene_through_structure": "entry", "person_exits_scene_through_structure": "exit"}


def read(clip: str, part: str) -> list[dict]:
    path = HERE / f"labels/meva/g421_{clip}.{part}.yml"
    return [ast.literal_eval(ln[2:]) for ln in path.read_text().splitlines() if ln.startswith("- {")]


def labels(clip: str) -> list[dict]:
    """Labelled events with the boxes of the first person in each."""
    acts = [r["act"] for r in read(clip, "activities") if "act" in r]
    people = {r["types"]["id1"] for r in read(clip, "types") if "types" in r and "person" in r["types"]["cset3"]}
    out = []
    for a in acts:
        name = next(iter(a["act2"]))
        if name in KINDS or name == "person_purchases":
            who = next(x["id1"] for x in a["actors"] if x["id1"] in people)
            f0, f1 = a["timespan"][0]["tsr0"]
            out.append({"type": KINDS.get(name, "purchase"), "start": f0 / FPS, "end": f1 / FPS, "who": who, "at": {}})
    boxes = {}
    for r in read(clip, "geom"):
        if g := r.get("geom"):
            x1, y1, x2, y2 = map(float, g["g0"].split())
            boxes.setdefault(g["id1"], {})[g["ts0"]] = (x1 / W, y1 / H, x2 / W, y2 / H)
    for e in out:
        e["at"] = {f: b for f, b in boxes[e["who"]].items() if e["start"] * FPS <= f <= e["end"] * FPS}
    return out


def iou(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    both = max(w, 0) * max(h, 0)
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def same_person(label: dict, track: list[tuple]) -> bool:
    hits = [(label["at"].get(round(b[0] * FPS)), b[2:]) for b in track]
    return any(g and iou(g, mine) >= MIN_IOU for g, mine in hits)


def pair(truth: list[dict], found: list[dict], tracks: dict) -> list[tuple[int, int]]:
    """Joins each label to at most one app event of the same type, time and person. Finds the most pairs."""
    from scipy.optimize import linear_sum_assignment

    ok = np.array(
        [
            [
                e["type"] == p["type"]
                and e["start"] - TOLERANCE_S <= p["t"] <= e["end"] + TOLERANCE_S
                and same_person(e, tracks[p["person"]])
                for p in found
            ]
            for e in truth
        ]
    ).reshape(len(truth), len(found))
    rows, cols = linear_sum_assignment(-ok.astype(int))
    return [(int(r), int(c)) for r, c in zip(rows, cols, strict=True) if ok[r, c]]


def f1(tp: int, n_truth: int, n_found: int) -> dict:
    p, r = tp / n_found if n_found else 0.0, tp / n_truth if n_truth else 0.0
    return {
        "right": tp,
        "labels": n_truth,
        "found": n_found,
        "precision": p,
        "recall": r,
        "f1": 2 * p * r / (p + r or 1),
    }


def score_clip(vid: str) -> dict:
    path = store.folder(vid) / "meta.json"
    if not path.exists() or store.load_meta(vid).get("status") != "ready":
        return {"skipped": "not processed yet"}
    scene = Scene(vid)
    tracks = events.by_track(scene.boxes)
    out = {"counts": counts(vid, tracks)}
    truth = labels(vid.removeprefix("coffee-"))
    doors = [z for z in scene.zones if z["kind"] == "door"]
    if doors:
        found = [e | {"zone": z["name"]} for z in doors for e in events.zone_events(scene.boxes, scene.staff, z)]
        real = [e for e in truth if e["type"] != "purchase"]
        pairs = pair(real, found, tracks)
        out["door"] = f1(len(pairs), len(real), len(found))
        for kind in ("entry", "exit"):
            tp = sum(real[r]["type"] == kind for r, _ in pairs)
            of = (sum(e["type"] == kind for e in x) for x in (real, found))
            out[f"door_{kind}"] = f1(tp, *of)
        out["missed"] = [brief(e) for i, e in enumerate(real) if i not in {r for r, _ in pairs}]
        out["false"] = [e for i, e in enumerate(found) if i not in {c for _, c in pairs}]
    counters = [z for z in scene.zones if z["kind"] == "counter"]
    if counters:
        stays = [e for z in counters for e in events.zone_events(scene.boxes, scene.staff, z)]
        buys = [e for e in truth if e["type"] == "purchase"]
        hit = [
            any(
                s["start"] <= e["end"] and s["end"] >= e["start"] and same_person(e, tracks[s["person"]]) for s in stays
            )
            for e in buys
        ]
        out["purchase"] = {"right": sum(hit), "labels": len(buys), "recall": sum(hit) / len(buys)}
        out["missed_purchases"] = [brief(e) for e, ok in zip(buys, hit, strict=True) if not ok]
    return out


def brief(e: dict) -> dict:
    return {"type": e["type"], "start": round(e["start"], 1), "end": round(e["end"], 1), "label_id": e["who"]}


def counts(vid: str, tracks: dict) -> list[dict]:
    boxes = [b for bs in tracks.values() for b in bs]
    out = []
    for t, real in json.loads((HERE / "hand_counts.json").read_text())[vid].items():
        near = min((b[0] for b in boxes), key=lambda x: abs(x - float(t)))
        out.append({"t": int(t), "real": real, "app": sum(b[0] == near for b in boxes)})
    return out


def count_error(rows: list[dict]) -> dict:
    e = np.array([r["app"] - r["real"] for r in rows], float)
    mean = float(np.mean([r["real"] for r in rows]))
    mae = float(np.abs(e).mean())
    rmse = float(np.sqrt((e**2).mean()))
    return {"mae": mae, "rmse": rmse, "bias": float(e.mean()), "mean_people": mean, "nmae": mae / mean, "n": len(rows)}


def total(clips: list[dict], key: str) -> dict | None:
    parts = [c.get(key) for c in clips]
    if None in parts:
        return None
    if key == "purchase":
        right, n = sum(p["right"] for p in parts), sum(p["labels"] for p in parts)
        return {"right": right, "labels": n, "recall": right / n}
    return f1(*(sum(p[k] for p in parts) for k in ("right", "labels", "found")))


def self_check() -> None:
    at = {30: (0.1, 0.1, 0.3, 0.5)}
    truth = [{"type": "entry", "start": 1.0, "end": 2.0, "who": 1, "at": at}]
    tracks = {7: [(1.0, 7, 0.1, 0.1, 0.3, 0.5)], 8: [(1.0, 8, 0.6, 0.1, 0.8, 0.5)]}
    assert pair(truth, [{"type": "entry", "t": 3.9, "person": 7}], tracks) == [(0, 0)]
    assert pair(truth, [{"type": "entry", "t": 4.1, "person": 7}], tracks) == []  # too late
    assert pair(truth, [{"type": "entry", "t": 2.0, "person": 8}], tracks) == []  # another person
    assert pair(truth, [{"type": "exit", "t": 2.0, "person": 7}], tracks) == []
    assert pair(truth, [], tracks) == []
    assert len([e for e in labels("1055") if e["type"] == "entry"]) == 9
