"""The five things the agent can do. Every number in an answer must come from one of these results."""

import base64
import json
import os
import threading
from functools import lru_cache

import cv2
import numpy as np

from app import events, store
from app.analyze import frame_at

VISION_MODEL = os.environ.get("VISION_MODEL", "qwen/qwen3.8-27b")
MAX_PEOPLE_ON_SHEET = 12
CELL_W, CELL_H = 220, 330
_models = threading.Lock()  # one local model runs at a time: they share state and memory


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
        self.boxes = events.steady(store.load_boxes(vid))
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
        if abs(near - t) > 0.5:  # nobody was in view
            return []
        return [
            {"id": b[1], "label": f"#{b[1]}", "box": [round(v, 4) for v in b[2:]]}
            for b in self.boxes
            if b[0] == near and (ids is None or b[1] in ids)
        ]


NO_STAFF = "No staff are marked, so everyone is treated as a customer."


def count_people(scene: Scene, role="any", start=None, end=None) -> tuple[dict, dict]:
    a, b = scene.window(start, end)
    ids = scene.ids(role)
    c = events.people_count(scene.boxes, ids, a, b, scene.meta.get("step", 0.2))
    result = {
        "role": role,
        "most_at_one_time": c["peak"],
        "time_of_most": clock(c["peak_t"]),
        "average_at_one_time": c["average"],
        "different_people_upper_estimate": c["tracks"],
        "note": "The upper estimate can count one person twice. Prefer most_at_one_time.",
    }
    if role != "any" and not scene.staff:
        result["warning"] = NO_STAFF
    return result, {"t": c["peak_t"], "boxes": scene.boxes_at(c["peak_t"], ids)}


def zone_stats(scene: Scene, zone=None) -> tuple[dict, dict | None]:
    if not scene.zones:
        return {"error": "No tables, counters or doors are marked in this video."}, None
    wanted = [z for z in scene.zones if zone and zone.lower() in z["name"].lower()] or scene.zones
    out, moments = [], []  # moments: (how much it matters, time, area)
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
                wait = e["end"] - e["start"] if e["wait_s"] is None else e["wait_s"]
                moments.append((wait, e["start"] if e["served_at"] is None else e["served_at"], z["name"]))
                moments.append((-1, e["start"], z["name"]))
        elif z["kind"] == "counter":
            stays = [e["stay_s"] for e in evs]
            item["visits"] = len(stays)
            if stays:
                item["average_stay"], item["longest_stay"] = span(float(np.mean(stays))), span(max(stays))
                longest = max(evs, key=lambda e: e["stay_s"])
                item["longest_stay_person"], item["longest_stay_began"] = longest["person"], clock(longest["start"])
                item["note"] = "Someone the camera lost for a while can count as two visits."
                moments += [(e["stay_s"], e["start"], z["name"]) for e in evs]
        else:
            for kind in ("entry", "exit"):
                ts = [e["t"] for e in evs if e["type"] == kind]
                item["entries" if kind == "entry" else "exits"] = len(ts)
                item[f"{kind}_times"] = [clock(t) for t in ts]
            moments += [(0, e["t"], z["name"]) for e in evs]
        out.append(item)
    result = {"zones": out}
    if not scene.staff:
        result["warning"] = NO_STAFF
    if not moments:
        return result, None
    first, *others = [{"t": t, "area": area} for _, t, area in sorted(moments, reverse=True)]
    return result, {**first, "boxes": scene.boxes_at(first["t"]), "others": others}


@lru_cache(maxsize=1)
def _finder():
    from ultralytics import YOLOE

    return YOLOE(os.environ.get("YOLOE_MODEL", "yoloe-26s-seg.pt"))


def find_objects(scene: Scene, name: str, start=None, end=None) -> tuple[dict, dict | None]:
    a, b = scene.window(start, end)
    best_t, best = a, []
    counts = []
    with _models:
        model = _finder()
        model.set_classes([name[:40]])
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


def blur_faces(crop: np.ndarray, people: list[tuple] = ()) -> np.ndarray:
    """Blurs the face of everyone in the crop. `people` are the known boxes in crop pixels.

    A person with no clear face gets the whole top of their box blurred, so a doubt costs detail and not privacy.
    """
    h, w = crop.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    with _models:
        res = _pose().predict(crop, conf=0.1, imgsz=640, verbose=False)[0]
    faces, unsure = [], []
    found = res.boxes.xyxy.tolist() if res.keypoints is not None else []
    for i, (x1, y1, x2, y2) in enumerate(found):
        pts = np.array(res.keypoints.data[i][:5].tolist())  # nose, eyes, ears
        seen = pts[pts[:, 2] > 0.3, :2] if len(pts) else pts
        if len(seen) < 2:
            unsure.append((x1, y1, x2, y2))
            continue
        cx, cy = seen.mean(0)
        r = max(float(np.ptp(seen[:, 0])) * 0.8, (x2 - x1) * 0.16, (y2 - y1) * 0.055)
        faces.append((cx, cy))
        cv2.ellipse(mask, (int(cx), int(cy)), (int(r), int(r * 1.35)), 0, 0, 360, 255, -1)
    for x1, y1, x2, y2 in [*unsure, *(people or [(0, 0, w, h)])]:
        top = y1 + 0.28 * (y2 - y1)
        if not any(x1 <= cx <= x2 and y1 <= cy <= top for cx, cy in faces):
            cv2.rectangle(mask, (int(x1), int(y1)), (int(x2), int(top)), 255, -1)
    k = max(min(h, w) // 8, 15)
    small = cv2.resize(crop, (max(1, w // k), max(1, h // k)), interpolation=cv2.INTER_AREA)
    out = crop.copy()
    out[mask > 0] = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)[mask > 0]
    return out


def close_up(scene: Scene, box: tuple) -> np.ndarray:
    """One person cut out of the video, with every face in the picture blurred."""
    t, tid, *_ = box
    img = frame_at(scene.video, t)
    h, w = img.shape[:2]

    def px(b):
        return max(0, int(b[2] * w)), max(0, int(b[3] * h)), min(w, int(b[4] * w)), min(h, int(b[5] * h))

    x1, y1, x2, y2 = px(box)
    people = []
    for b in scene.boxes:
        if b[0] == t:
            a1, b1, a2, b2 = px(b)
            if a1 < x2 and a2 > x1 and b1 < y2 and b2 > y1:
                people.append((a1 - x1, b1 - y1, a2 - x1, b2 - y1))
    return blur_faces(img[y1:y2, x1:x2], people)


def contact_sheet(scene: Scene, boxes: list[tuple]) -> np.ndarray:
    """Numbered close-ups with blurred faces. This is the only picture that leaves the server."""
    cells = []
    for box in boxes:
        crop = close_up(scene, box)
        k = min(CELL_W / crop.shape[1], (CELL_H - 34) / crop.shape[0])
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * k)), max(1, int(crop.shape[0] * k))))
        cell = np.full((CELL_H, CELL_W, 3), 255, np.uint8)
        cell[34 : 34 + crop.shape[0], : crop.shape[1]] = crop
        cv2.putText(cell, f"#{box[1]}", (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 200), 2)
        cells.append(cell)
    while len(cells) % 4:
        cells.append(np.full((CELL_H, CELL_W, 3), 255, np.uint8))
    return np.vstack([np.hstack(cells[i : i + 4]) for i in range(0, len(cells), 4)])


def inspect_people(scene: Scene, question: str, role="any", start=None, end=None, see=None) -> tuple[dict, dict | None]:
    a, b = scene.window(start, end)
    wanted = scene.ids(role)
    inner = [x for x in scene.boxes if a <= x[0] <= b and x[1] in wanted]
    largest = {x[1]: x for x in sorted(inner, key=lambda x: (x[4] - x[2]) * (x[5] - x[3]))}  # the last one wins
    shown = list(largest.values())[::-1]
    left_out = len(shown[MAX_PEOPLE_ON_SHEET:])
    ids = [x[1] for x in shown[:MAX_PEOPLE_ON_SHEET]]
    if not ids:
        return {"error": "Nobody matches."}, None
    sheet = contact_sheet(scene, shown[:MAX_PEOPLE_ON_SHEET])
    jpg = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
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
    r = see(
        model=VISION_MODEL,
        messages=[{"role": "user", "content": content}],
        response_format={"type": "json_object"},
        temperature=0,
        max_tokens=2000,
    )
    data = json.loads(r.choices[0].message.content)
    match = [int(str(p).lstrip("#")) for p in data.get("people", []) if str(p).lstrip("#").isdigit()]
    match = [p for p in dict.fromkeys(match) if p in ids]  # the model may only name people on the sheet
    result = {
        "matching_people": match,
        "matches": len(match),
        "people_checked": len(ids),
        "reason": str(data.get("reason", ""))[:300],
        "ai_judgement": True,
        "note": "Someone the camera lost for a while can have two numbers.",
    }
    if left_out:
        result["people_not_checked"] = left_out
        result["warning"] = "Only the people closest to the camera were checked."
    if not match:
        return result, None
    t = largest[match[0]][0]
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
