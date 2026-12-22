"""Applies evals/sample_setup.json to the processed samples: python -m app.samples"""

import json
from pathlib import Path

from app import store

SETUP = Path(__file__).parent.parent / "evals" / "sample_setup.json"


def person_at(boxes: list[tuple], t: float, x: float, y: float) -> int:
    """The smallest box that covers a point. A point survives a new analysis, but a track number does not."""
    near = min((b[0] for b in boxes), key=lambda v: abs(v - t))
    hits = [b for b in boxes if b[0] == near and b[2] <= x <= b[4] and b[3] <= y <= b[5]]
    if not hits:
        raise ValueError(f"Nobody at {t} s, ({x}, {y})")
    return min(hits, key=lambda b: (b[4] - b[2]) * (b[5] - b[3]))[1]


def apply() -> None:
    config = json.loads(SETUP.read_text("utf-8"))
    for vid, item in config["videos"].items():
        if not (store.folder(vid) / "meta.json").exists() or store.load_meta(vid)["status"] != "ready":
            print("skipped, not ready:", vid)
            continue
        boxes = store.load_boxes(vid)
        staff = sorted({person_at(boxes, *p) for p in item["staff_at"]})
        roles = {person_at(boxes, *p): "customer" for p in item.get("customers_at", [])}
        zones = item.get("zones") or config["views"][item["view"]]
        store.update_meta(
            vid, name=item["name"], zones=zones, staff=staff, roles=roles, suggestions=item["suggestions"]
        )
        store.clear_answers(vid)
        print(vid, "staff", staff)


if __name__ == "__main__":
    apply()
