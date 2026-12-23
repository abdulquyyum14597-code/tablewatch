"""The five things the agent can do. Every number in an answer must come from one of these results."""

import base64
import json
import os
import threading
from functools import lru_cache

import cv2
import numpy as np

from app import events, store
from app.analyze import MODEL, frame_at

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
        looks: dict[int, dict] = {}
        for tid, second, h in con.execute("SELECT tid, second, clothing FROM looks"):
            looks.setdefault(tid, {})[second] = json.loads(h)
        con.close()
        manual = {int(k): v for k, v in self.meta.get("roles", {}).items()}
        self.staff = events.staff_ids(clothing, self.meta.get("staff", []), manual)
        refs = [clothing[p] for p in self.meta.get("staff", []) if clothing.get(p)]
        sure = {t for t, role in manual.items() if role == "staff"}
        self.boxes = events.split_staff(self.boxes, looks, self.staff - sure, refs)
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
    ids, step = scene.ids(role), scene.meta.get("step", 0.2)
    if b - a < step and scene.boxes:  # one moment can fall between two samples
        near = min((x[0] for x in scene.boxes), key=lambda t: abs(t - a))
        a = b = near if abs(near - a) <= 0.5 else a
    c = events.people_count(scene.boxes, ids, a, b, step)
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
    out, moments = [], []  # moments: (how much it matters, time, area, event)
    for z in wanted:
        evs = events.zone_events(scene.boxes, scene.staff, z)
        item = {"name": z["name"], "kind": z["kind"]}
        if z["kind"] == "table":
            item["stays"] = [
                {
                    "sat_down": clock(e["start"]),
                    "left": "still there at the end" if e["end"] > scene.meta["duration"] - 1 else clock(e["end"]),
                    "stayed": span(e["end"] - e["start"]),
                    "most_guests": e["most_guests"],
                    "staff_came_after": "no staff visit seen" if e["wait_s"] is None else span(e["wait_s"]),
                }
                for e in evs
            ]
            for e in evs:
                wait = e["end"] - e["start"] if e["wait_s"] is None else e["wait_s"]
                moments.append((wait, e["start"] if e["served_at"] is None else e["served_at"], z["name"], ""))
                moments.append((-1, e["start"], z["name"], ""))
        elif z["kind"] == "counter":
            stays = [e["stay_s"] for e in evs]
            item["visits"] = len(stays)
            if stays:
                item["average_stay"], item["longest_stay"] = span(float(np.mean(stays))), span(max(stays))
                longest = max(evs, key=lambda e: e["stay_s"])
                item["longest_stay_person"], item["longest_stay_began"] = (
                    f"#{longest['person']}",
                    clock(longest["start"]),
                )
                item["note"] = "Someone the camera lost for a while can count as two visits."
                moments += [(e["stay_s"], e["start"], z["name"], "") for e in evs]
        else:
            for kind in ("entry", "exit"):
                ts = [e["t"] for e in evs if e["type"] == kind]
                item["entries" if kind == "entry" else "exits"] = len(ts)
                item[f"{kind}_times"] = [clock(t) for t in ts]
            moments += [(0, e["t"], z["name"], e["type"]) for e in evs]
        out.append(item)
    result = {"zones": out}
    doors = [z for z in out if z["kind"] == "door"]
    # the AI must not add them up itself, and a part of the doors is not a total
    if len(doors) > 1 and len(doors) == sum(z["kind"] == "door" for z in scene.zones):
        result["all_doors"] = {k: sum(d[k] for d in doors) for k in ("entries", "exits")}
    if not scene.staff:
        result["warning"] = NO_STAFF
    if not moments:
        return result, None
    first, *others = [{"t": t, "area": area, "event": event} for _, t, area, event in sorted(moments, reverse=True)]
    return result, {**first, "boxes": scene.boxes_at(first["t"]), "others": others}


@lru_cache(maxsize=1)
def _finder():
    from ultralytics import YOLOE

    return YOLOE(os.environ.get("YOLOE_MODEL", "yoloe-26s-seg.pt"))


@lru_cache(maxsize=1)
def _common():
    from ultralytics import YOLO

    return YOLO(MODEL)


SAME = {
    "bag": ("handbag", "backpack", "suitcase"),
    "purse": ("handbag",),
    "phone": ("cell phone",),
    "mug": ("cup",),
    "sofa": ("couch",),
    "plant": ("potted plant",),
}


def common_ids(name: str, names: dict[int, str]) -> list[int]:
    """The classes that the main YOLO model already knows for this noun."""
    word = name.strip().lower()
    for w in (word, word.removesuffix("s"), word.removesuffix("es")):
        if ids := [i for i, n in names.items() if n in SAME.get(w, (w,))]:
            return ids
    return []


def find_objects(scene: Scene, name: str, start=None, end=None) -> tuple[dict, dict | None]:
    """Common things come from the main model, which is better at them. YOLOE looks for everything else."""
    a, b = scene.window(start, end)
    best_t, best = a, []
    counts = []
    with _models:
        model = _common()
        ids = common_ids(name, model.names)
        if not ids:
            model = _finder()
            model.set_classes([name[:40]])
        for t in np.linspace(a, max(a, b - 0.5), 5):
            img = frame_at(scene.video, float(t))
            r = model.predict(img, classes=ids or None, conf=0.25, imgsz=1280, agnostic_nms=True, verbose=False)[0]
            found = r.boxes.xyxyn.tolist()
            counts.append(len(found))
            if len(found) > len(best):
                best_t, best = float(t), found
    result = {
        "object": name,
        "most_seen_at_one_time": max(counts),
        "time": clock(best_t),
        "moments_checked": len(counts),
        "note": "This is an estimate. Small or partly hidden things can be missed.",
    }
    boxes = [{"id": None, "label": name, "box": [round(v, 4) for v in bx]} for bx in best]
    return result, {"t": best_t, "boxes": boxes} if best else None


@lru_cache(maxsize=1)
def _pose():
    from ultralytics import YOLO

    return YOLO("yolo26n-pose.pt")


def blur_faces(img: np.ndarray, people: list[tuple] = ()) -> np.ndarray:
    """Blurs the face of everyone in the picture. `people` are the known boxes in pixels.

    Each known person needs a clear face of their own. Without one, the whole top of their box is blurred, so a doubt
    costs detail and not privacy.
    """
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    with _models:
        res = _pose().predict(img, conf=0.1, imgsz=640, verbose=False)[0]
    clear, unsure = [], []
    found = res.boxes.xyxy.tolist() if res.keypoints is not None else []
    for i, (x1, y1, x2, y2) in enumerate(found):
        pts = np.array(res.keypoints.data[i][:5].tolist())  # nose, eyes, ears
        seen = pts[pts[:, 2] > 0.3, :2] if len(pts) else pts
        if len(seen) < 2:
            unsure.append((x1, y1, x2, y2))
            continue
        cx, cy = seen.mean(0)
        r = max(float(np.ptp(seen[:, 0])) * 0.8, (x2 - x1) * 0.16, (y2 - y1) * 0.055)
        cv2.ellipse(mask, (int(cx), int(cy)), (int(r), int(r * 1.35)), 0, 0, 360, 255, -1)
        if all(abs(cx - fx) > r or abs(cy - fy) > r for (fx, fy), _ in clear):  # the model can find one face twice
            clear.append(((cx, cy), (x1, y1, x2, y2)))
    for person in people:
        own = max(clear, key=lambda c: overlap(c[1], person), default=None)
        if own and overlap(own[1], person) >= 0.5:
            clear.remove(own)
        else:
            unsure.append(person)
    for x1, y1, x2, y2 in unsure:
        top = y1 + 0.4 * (y2 - y1)
        cv2.rectangle(mask, (int(x1), int(y1)), (int(x2), int(top)), 255, -1)
    k = max(min(h, w) // 16, 15)
    small = cv2.resize(img, (max(1, w // k), max(1, h // k)), interpolation=cv2.INTER_AREA)
    out = img.copy()
    out[mask > 0] = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)[mask > 0]
    return out


def overlap(a: tuple, b: tuple) -> float:
    """Shared area divided by joint area, from 0 to 1."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    both = max(w, 0) * max(h, 0)
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def close_up(scene: Scene, box: tuple) -> np.ndarray:
    """One person cut out of the video, with every face in the picture blurred.

    Faces are looked for in a wider picture first. A neighbour cut off by the edge is hard to recognise.
    """
    t = box[0]
    img = frame_at(scene.video, t)
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, int(box[2] * w)), max(0, int(box[3] * h)), min(w, int(box[4] * w)), min(h, int(box[5] * h))
    mx, my = x2 - x1, (y2 - y1) // 2
    left, top, right, bottom = max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)
    people = []
    for b in scene.boxes:
        a1, b1, a2, b2 = b[2] * w, b[3] * h, b[4] * w, b[5] * h
        if b[0] == t and a1 < x2 and a2 > x1 and b1 < y2 and b2 > y1:
            people.append((a1 - left, b1 - top, a2 - left, b2 - top))
    wide = blur_faces(img[top:bottom, left:right], people)
    return wide[y1 - top : y2 - top, x1 - left : x2 - left]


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
        "matching_people": [f"#{p}" for p in match],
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


def _or_null(prop: dict) -> dict:
    out = {**prop, "type": [prop["type"], "null"]}
    return {**out, "enum": [*prop["enum"], None]} if "enum" in prop else out


def _spec(name: str, text: str, props: dict, required=()) -> dict:
    # The AI often sends null for a value it leaves out, and Groq refuses the whole request if the type forbids it.
    props = {k: v if k in required else _or_null(v) for k, v in props.items()}
    params = {"type": "object", "properties": props, "required": list(required)}
    return {"type": "function", "function": {"name": name, "description": text, "parameters": params}}


SPECS = [
    _spec(
        "count_people",
        "How many people, customers or staff are in the whole picture: at most, on average, and when it was busiest. "
        "Not for one table or door.",
        {**_ROLE, **_TIME},
    ),
    _spec(
        "zone_stats",
        "People and times at tables, counters and doors: how many guests sat down and when, how long until staff came, "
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
