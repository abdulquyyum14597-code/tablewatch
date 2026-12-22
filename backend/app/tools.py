"""The five things the agent can do. Every number in an answer must come from one of these results."""

import base64
import json
import os
from functools import lru_cache

import cv2
import numpy as np

from app import events, store
from app.analyze import frame_at

VISION_MODEL = os.environ.get("VISION_MODEL", "qwen/qwen3.8-27b")
MAX_PEOPLE_ON_SHEET = 12
CELL_W, CELL_H = 220, 330


def clock(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def span(s: float) -> str:
    s = round(s)
    return f"{s} seconds" if s < 60 else f"{s // 60} min {s % 60} s"


class Scene:
    """Everything known about one video, loaded once per question."""

    def __init__(self, vid: str):
        self.vid = vid
        self.meta = store.load_meta(vid)
        self.video = store.folder(vid) / "video.mp4"
        self.boxes = store.load_boxes(vid)
        con = store.connect(vid)
        clothing = {r[0]: json.loads(r[1]) for r in con.execute("SELECT tid, clothing FROM people")}
        con.close()
        manual = {int(k): v for k, v in self.meta.get("roles", {}).items()}
        self.staff = events.staff_ids(clothing, self.meta.get("staff", []), manual)
        self.people = set(events.by_track(self.boxes))
        self.zones = self.meta.get("zones", [])

    def window(self, start=None, end=None) -> tuple[float, float]:
        last = self.meta["duration"]
        a = min(max(float(start or 0), 0), last)
        b = min(max(float(end if end is not None else last), a), last)
        return a, b

    def ids(self, role: str) -> set[int]:
        if role == "staff":
            return self.people & self.staff
        return self.people - self.staff if role == "customer" else self.people

    def boxes_at(self, t: float, ids: set[int] | None = None) -> list[dict]:
        if not self.boxes:
            return []
        near = min((b[0] for b in self.boxes), key=lambda x: abs(x - t))
        return [
            {"id": b[1], "label": f"#{b[1]}", "box": [round(v, 4) for v in b[2:]]}
            for b in self.boxes
            if b[0] == near and (ids is None or b[1] in ids)
        ]


def count_people(scene: Scene, role="any", start=None, end=None) -> tuple[dict, dict]:
    a, b = scene.window(start, end)
    ids = scene.ids(role)
    c = events.people_count(scene.boxes, ids, a, b)
    result = {
        "role": role,
        "most_at_one_time": c["peak"],
        "time_of_most": clock(c["peak_t"]),
        "average_at_one_time": c["average"],
        "different_people_upper_estimate": c["tracks"],
        "note": "The upper estimate can count one person twice. Prefer most_at_one_time.",
    }
    if role != "any" and not scene.staff:
        result["warning"] = "No staff are marked, so everyone is treated as a customer."
    return result, {"t": c["peak_t"], "boxes": scene.boxes_at(c["peak_t"], ids)}


def zone_stats(scene: Scene, zone=None) -> tuple[dict, dict | None]:
    if not scene.zones:
        return {"error": "No tables, counters or doors are marked in this video."}, None
    wanted = [z for z in scene.zones if zone and zone.lower() in z["name"].lower()] or scene.zones
    out, proof, worst = [], None, -1.0
    for z in wanted:
        evs = events.zone_events(scene.boxes, scene.staff, z)
        item = {"name": z["name"], "kind": z["kind"]}
        if z["kind"] == "table":
            item["stays"] = [
                {
                    "sat_down": clock(e["start"]),
                    "left": "still there at the end" if e["end"] > scene.meta["duration"] - 1 else clock(e["end"]),
                    "most_guests": e["most_guests"],
                    "staff_came_after": "no staff visit seen" if e["wait_s"] is None else span(e["wait_s"]),
                }
                for e in evs
            ]
            for e in evs:
                w = e["end"] - e["start"] if e["wait_s"] is None else e["wait_s"]
                if w > worst:
                    worst, proof = w, e["served_at"] or e["start"]
        elif z["kind"] == "counter":
            stays = [e["stay_s"] for e in evs]
            item["visits"] = len(stays)
            if stays:
                item["average_stay"], item["longest_stay"] = span(float(np.mean(stays))), span(max(stays))
                longest = max(evs, key=lambda e: e["stay_s"])
                item["longest_stay_person"], item["longest_stay_began"] = longest["person"], clock(longest["start"])
                if longest["stay_s"] > worst:
                    worst, proof = longest["stay_s"], (longest["start"] + longest["end"]) / 2
        else:
            for kind in ("entry", "exit"):
                ts = [e["t"] for e in evs if e["type"] == kind]
                item["entries" if kind == "entry" else "exits"] = len(ts)
                item[f"{kind}_times"] = [clock(t) for t in ts]
            if evs and proof is None:
                proof = evs[0]["t"]
        out.append(item)
    if proof is None:
        return {"zones": out}, None
    return {"zones": out}, {"t": proof, "boxes": scene.boxes_at(proof)}


@lru_cache(maxsize=1)
def _finder():
    from ultralytics import YOLOE

    return YOLOE(os.environ.get("YOLOE_MODEL", "yoloe-26s-seg.pt"))


def find_objects(scene: Scene, name: str, start=None, end=None) -> tuple[dict, dict | None]:
    a, b = scene.window(start, end)
    model = _finder()
    model.set_classes([name[:40]])
    best_t, best = a, []
    counts = []
    for t in np.linspace(a, max(a, b - 0.5), 5):
        r = model.predict(frame_at(scene.video, float(t)), conf=0.25, imgsz=1280, verbose=False)[0]
        found = r.boxes.xyxyn.tolist()
        counts.append(len(found))
        if len(found) > len(best):
            best_t, best = float(t), found
    result = {
        "object": name,
        "most_seen_at_one_time": max(counts),
        "time": clock(best_t),
        "moments_checked": len(counts),
    }
    boxes = [{"id": None, "label": name, "box": [round(v, 4) for v in bx]} for bx in best]
    return result, {"t": best_t, "boxes": boxes} if best else None


@lru_cache(maxsize=1)
def _pose():
    from ultralytics import YOLO

    return YOLO("yolo26n-pose.pt")


def blur_face(crop: np.ndarray) -> np.ndarray:
    """Blurs the face and keeps the hair outline. With no clear face it blurs the middle of the head anyway."""
    out = crop.copy()
    h, w = out.shape[:2]
    cx, cy, r = w * 0.5, h * 0.1, max(w * 0.17, h * 0.05)
    res = _pose().predict(crop, conf=0.2, imgsz=320, verbose=False)[0]
    if res.keypoints is not None and len(res.boxes):
        big = int(res.boxes.xywh[:, 2:].prod(1).argmax())
        pts = res.keypoints.data[big][:5].tolist()  # nose, eyes, ears
        seen = np.array([p[:2] for p in pts if p[2] > 0.3])
        if len(seen) >= 2:
            cx, cy = seen.mean(0)
            r = max(float(np.ptp(seen[:, 0])) * 0.8, w * 0.1, h * 0.04)
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (int(cx), int(cy)), (int(r), int(r * 1.35)), 0, 0, 360, 255, -1)
    k = max(int(r) | 1, 15)
    small = cv2.resize(out, (max(1, w // k), max(1, h // k)), interpolation=cv2.INTER_AREA)
    out[mask > 0] = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)[mask > 0]
    return out


def contact_sheet(scene: Scene, ids: list[int]) -> np.ndarray:
    """Numbered close-ups with blurred faces. This is the only picture that leaves the server."""
    cells = []
    for tid in ids:
        crop = blur_face(cv2.imread(str(store.folder(scene.vid) / "crops" / f"{tid}.jpg")))
        k = min(CELL_W / crop.shape[1], (CELL_H - 34) / crop.shape[0])
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * k)), max(1, int(crop.shape[0] * k))))
        cell = np.full((CELL_H, CELL_W, 3), 255, np.uint8)
        cell[34 : 34 + crop.shape[0], : crop.shape[1]] = crop
        cv2.putText(cell, f"#{tid}", (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 200), 2)
        cells.append(cell)
    while len(cells) % 4:
        cells.append(np.full((CELL_H, CELL_W, 3), 255, np.uint8))
    return np.vstack([np.hstack(cells[i : i + 4]) for i in range(0, len(cells), 4)])


def inspect_people(
    scene: Scene, question: str, role="any", start=None, end=None, client=None
) -> tuple[dict, dict | None]:
    a, b = scene.window(start, end)
    size = {}
    for t, tid, x1, y1, x2, y2 in scene.boxes:
        if a <= t <= b:
            size[tid] = max(size.get(tid, 0), (x2 - x1) * (y2 - y1))
    ids = sorted(scene.ids(role) & set(size), key=size.get, reverse=True)[:MAX_PEOPLE_ON_SHEET]
    if not ids:
        return {"error": "Nobody matches."}, None
    jpg = cv2.imencode(".jpg", contact_sheet(scene, ids), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
    if folder := os.environ.get("SAVE_SENT_IMAGES"):
        with open(os.path.join(folder, f"{scene.vid}-{len(os.listdir(folder))}.jpg"), "wb") as f:
            f.write(jpg)
    prompt = (
        "Each picture is one person from a security camera, with a number above it. Faces are blurred on purpose. "
        f"Question: {question}\n"
        'Reply with JSON only: {"people": [numbers that match, best first], "reason": "one short sentence"}. '
        "Use an empty list if you cannot tell. Do not guess names, ethnicity, religion or health."
    )
    image = {"url": "data:image/jpeg;base64," + base64.b64encode(jpg).decode()}
    content = [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": image}]
    r = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[{"role": "user", "content": content}],
        response_format={"type": "json_object"},
        temperature=0,
        max_tokens=2000,
    )
    data = json.loads(r.choices[0].message.content)
    match = [int(str(p).lstrip("#")) for p in data.get("people", []) if str(p).lstrip("#").isdigit()]
    match = [p for p in match if p in ids]  # the model may only name people on the sheet
    result = {
        "matching_people": match,
        "matches": len(match),
        "people_checked": len(ids),
        "reason": str(data.get("reason", ""))[:300],
        "ai_judgement": True,
    }
    if not match:
        return result, None
    t = next(b[0] for b in sorted(scene.boxes, key=lambda b: -(b[4] - b[2]) * (b[5] - b[3])) if b[1] == match[0])
    return result, {"t": t, "boxes": scene.boxes_at(t, set(match))}


def show_moment(scene: Scene, time: float) -> tuple[dict, dict]:
    t, _ = scene.window(time)
    boxes = scene.boxes_at(t)
    staff = sum(b["id"] in scene.staff for b in boxes)
    return {"time": clock(t), "people_in_view": len(boxes), "staff_in_view": staff}, {"t": t, "boxes": boxes}


_TIME = {
    "start": {"type": "number", "description": "Start, in seconds. Leave out for the whole video."},
    "end": {"type": "number", "description": "End, in seconds."},
}
_ROLE = {"role": {"type": "string", "enum": ["any", "customer", "staff"]}}


def _spec(name: str, text: str, props: dict, required=()) -> dict:
    params = {"type": "object", "properties": props, "required": list(required)}
    return {"type": "function", "function": {"name": name, "description": text, "parameters": params}}


SPECS = [
    _spec("count_people", "How many people, customers or staff are in the video.", {**_ROLE, **_TIME}),
    _spec(
        "zone_stats",
        "Times at tables, counters and doors: when guests sat down, how long until staff came, "
        "how long people stood at the counter, and how many people came in or went out.",
        {"zone": {"type": "string", "description": "Name of one area. Leave out for all."}},
    ),
    _spec(
        "find_objects",
        "Counts things that are not people, such as bags, cups or laptops.",
        {"name": {"type": "string", "description": "One singular noun, for example 'backpack'."}, **_TIME},
        ["name"],
    ),
    _spec(
        "inspect_people",
        "Looks at close-ups to answer questions about appearance: hair, clothes, glasses, who carries what.",
        {"question": {"type": "string"}, **_ROLE, **_TIME},
        ["question"],
    ),
    _spec(
        "show_moment", "Who is in view at one time.", {"time": {"type": "number", "description": "Seconds"}}, ["time"]
    ),
]
TOOLS = {f.__name__: f for f in (count_people, zone_stats, find_objects, inspect_people, show_moment)}
