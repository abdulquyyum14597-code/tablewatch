"""Video in, tracked people out. Runs on a laptop CPU or a GPU."""

import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from app import events, store

SAMPLE_FPS = 5
MODEL = os.environ.get("YOLO_MODEL", "yolo26m.pt")
IMGSZ = int(os.environ.get("YOLO_IMGSZ", "1280"))
TRACKER = os.environ.get("YOLO_TRACKER", str(Path(__file__).parent / "tracker.yaml"))
MAX_WIDTH = 1280


def to_web_video(src: Path, dst: Path, max_seconds: float | None = None) -> None:
    """Re-encodes to H.264 at a steady 25 frames per second, so frame numbers give true times. Drops sound."""
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-i", str(src)]
    if max_seconds:
        cmd += ["-t", str(max_seconds)]
    cmd += ["-an", "-map_metadata", "-1", "-vf", f"fps=25,scale='trunc(min({MAX_WIDTH},iw)/2)*2':-2", "-c:v", "libx264"]
    cmd += ["-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]
    subprocess.run(cmd, check=True, timeout=600, stdin=subprocess.DEVNULL)


def is_video(head: bytes) -> bool:
    """MP4, MOV, WebM, MKV or AVI by the first bytes. Playlists could make ffmpeg open other files."""
    return head[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free") or head[:4] in (b"\x1aE\xdf\xa3", b"RIFF")


def probe(path: Path) -> tuple[float, float, int, int]:
    cap = cv2.VideoCapture(str(path))
    fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    w, h = int(cap.get(3)), int(cap.get(4))
    cap.release()
    if not fps or not w:
        raise ValueError("This file is not a readable video.")
    return max(n, 0) / fps, fps, w, h


def frame_at(path: Path, t: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"No picture at {t:.1f} s")
    return img


def clothing_histogram(crop: np.ndarray) -> np.ndarray:
    """Colours of the upper body: 12 hues x 3 strengths, plus 4 grey levels."""
    h, w = crop.shape[:2]
    torso = crop[int(h * 0.2) : max(int(h * 0.5), int(h * 0.2) + 1), int(w * 0.25) : max(int(w * 0.75), 1)]
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    grey = (hsv[:, 1] < 50) | (hsv[:, 2] < 50)
    colour = hsv[~grey]
    a = np.bincount(colour[:, 0] // 15 * 3 + np.minimum((colour[:, 1] - 50) // 69, 2), minlength=36)
    b = np.bincount(hsv[grey, 2] // 64, minlength=4)
    out = np.concatenate([a, b]).astype(float)
    return out / max(out.sum(), 1)


def analyze(vid: str) -> dict:
    from ultralytics import YOLO

    path = store.folder(vid) / "video.mp4"
    duration, fps, w, h = probe(path)
    store.update_meta(vid, status="working", progress=0, duration=duration, width=w, height=h)
    step = max(1, round(fps / SAMPLE_FPS))
    store.update_meta(vid, step=step / fps)
    model = YOLO(MODEL)
    cap = cv2.VideoCapture(str(path))
    rows, clothes = [], {}
    i = 0
    while cap.grab():
        if i % step == 0:
            ok, img = cap.retrieve()
            if not ok:
                break
            t = round(i / fps, 2)
            r = model.track(img, persist=True, classes=[0], imgsz=IMGSZ, conf=0.1, tracker=TRACKER, verbose=False)[0]
            if r.boxes.id is not None:
                for tid, (x1, y1, x2, y2) in zip(r.boxes.id.int().tolist(), r.boxes.xyxy.tolist(), strict=True):
                    rows.append((t, tid, x1 / w, y1 / h, x2 / w, y2 / h))
                    crop = img[max(0, int(y1)) : int(y2), max(0, int(x1)) : int(x2)]
                    if crop.size == 0:
                        continue
                    clothes[t, tid] = clothing_histogram(crop)
            if i % (step * 25) == 0:
                store.update_meta(vid, progress=round(i / fps / duration, 2))
        i += 1
    cap.release()

    save(vid, rows, clothes)
    return store.update_meta(vid, status="ready", progress=1)


def save(vid: str, rows: list[tuple], clothes: dict[tuple[float, int], np.ndarray]) -> None:
    """Cleans the tracks and stores them. `clothes` has a histogram for each (time, person)."""
    rows = events.one_box_each(rows)
    hists = defaultdict(list)
    for t, tid, *_ in rows:
        if (t, tid) in clothes:
            hists[tid].append(clothes[t, tid])
    same = events.join_tracks(rows, {k: np.mean(h, axis=0) for k, h in hists.items()})
    looks, best = defaultdict(lambda: defaultdict(list)), {}
    for i, (t, tid, x1, y1, x2, y2) in enumerate(rows):
        first = same.get(tid, tid)
        rows[i] = (t, first, x1, y1, x2, y2)
        if (t, tid) in clothes:
            looks[first][int(t)].append(clothes[t, tid])
        best[first] = max(best.get(first, (0, 0)), ((x2 - x1) * (y2 - y1), t))

    con = store.connect(vid)
    with con:
        con.executescript("DELETE FROM boxes; DELETE FROM people; DELETE FROM looks; DELETE FROM answers;")
        con.executemany("INSERT INTO boxes VALUES(?,?,?,?,?,?)", rows)
        people, seconds = [], []
        for tid, by_second in looks.items():
            every = [h for hs in by_second.values() for h in hs]
            people.append((tid, as_json(every), best[tid][1]))
            seconds += [(tid, s, as_json(hs)) for s, hs in by_second.items()]
        con.executemany("INSERT INTO people VALUES(?,?,?)", people)
        con.executemany("INSERT INTO looks VALUES(?,?,?)", seconds)
    con.close()


def as_json(hists: list[np.ndarray]) -> str:
    return json.dumps(np.mean(hists, axis=0).round(4).tolist())


def add_sample(vid: str, src: str, name: str, credit: str) -> None:
    """python -m app.analyze <id> <video file> <name> <credit>"""
    store.folder(vid).mkdir(parents=True, exist_ok=True)
    to_web_video(Path(src), store.folder(vid) / "video.mp4")
    store.update_meta(vid, name=name, credit=credit, sample=True, created=0)
    analyze(vid)


if __name__ == "__main__":
    add_sample(*sys.argv[1:5])
