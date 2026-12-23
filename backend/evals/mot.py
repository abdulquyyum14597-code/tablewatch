"""Tracking and counting scores on MOT17. Runs the app's own `add_sample`, so it uses the settings that users get."""

import hashlib
import inspect
import json
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from app import analyze, events, store
from evals.fetch_mot17 import DATA, SEQS

TRACKEVAL_COMMIT = "12c8791b303e0a0b50f753af204249e622d0281a"
MIN_VISIBLE = 0.25
EVERY_FRAME = 25  # the app makes 25 fps video. We label the frames 25 fps, so it keeps and checks each one.


def settings(fps: int) -> str:
    code = hashlib.sha256(Path(analyze.__file__).read_bytes())
    for part in (events.one_box_each, events.same_body, events.join_tracks):
        code.update(inspect.getsource(part).encode())
    if Path(analyze.TRACKER).exists():
        code.update(Path(analyze.TRACKER).read_bytes())
    return f"{analyze.MODEL} {analyze.IMGSZ} {Path(analyze.TRACKER).name} {fps}fps {code.hexdigest()[:8]}"


def run_app(seq: str, fps: int) -> tuple[list[tuple], float]:
    """Boxes from the app and seconds for each frame. Uses the saved result if the app code has not changed."""
    vid = f"{seq}-{fps}fps"
    old_data, old_fps = store.DATA, analyze.SAMPLE_FPS
    store.DATA, analyze.SAMPLE_FPS = DATA / "runs", fps
    try:
        meta = store.load_meta(vid) if (store.folder(vid) / "meta.json").exists() else {}
        if meta.get("name") != settings(fps) or meta.get("status") != "ready" or "seconds" not in meta:
            shutil.rmtree(store.folder(vid), ignore_errors=True)
            store.folder(vid).mkdir(parents=True)
            avi = store.folder(vid) / "frames.avi"  # the original JPEG files, not compressed again
            cmd = [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-v",
                "error",
                "-framerate",
                "25" if fps == EVERY_FRAME else "30",
            ]
            frames = DATA / f"MOT17/train/{seq}-FRCNN/img1/%06d.jpg"
            subprocess.run([*cmd, "-i", str(frames), "-c", "copy", str(avi)], check=True)
            start = time.perf_counter()
            analyze.add_sample(vid, str(avi), settings(fps), "MOT17, CC BY-NC-SA 3.0, evaluation only")
            store.update_meta(vid, seconds=time.perf_counter() - start)
            avi.unlink()
        boxes = store.load_boxes(vid)
        return boxes, store.load_meta(vid)["seconds"]
    finally:
        store.DATA, analyze.SAMPLE_FPS = old_data, old_fps


def score(seqs: list[str], fps: int) -> dict:
    """HOTA, MOTA and IDF1 from TrackEval, and counting errors. Labels keep only the frames that the app looks at."""
    step = 1 if fps == EVERY_FRAME else 30 // fps
    work = DATA / f"trackeval-{fps}fps-{len(seqs)}"
    shutil.rmtree(work, ignore_errors=True)
    info, seconds, errors, truth = {}, 0.0, [], []
    for seq in seqs:
        folder = DATA / f"MOT17/train/{seq}-FRCNN"
        ini = dict(ln.split("=") for ln in (folder / "seqinfo.ini").read_text().split() if "=" in ln)
        w, h, last = int(ini["imWidth"]), int(ini["imHeight"]), int(ini["seqLength"])
        n = (last - 1) // step + 1
        info[seq] = n
        gt = np.loadtxt(folder / "gt/gt.txt", delimiter=",")
        gt = gt[(gt[:, 0] - 1) % step == 0]
        gt[:, 0] = (gt[:, 0] - 1) // step + 1
        boxes, sec = run_app(seq, fps)
        seconds += sec
        kept = [b for bs in events.by_track(boxes).values() for b in bs]  # the tracks that the app reports
        rows = [
            (round(t * fps) + 1, tid, x1 * w + 1, y1 * h + 1, (x2 - x1) * w, (y2 - y1) * h, 1, -1, -1, -1)
            for t, tid, x1, y1, x2, y2 in kept
        ]
        (work / f"gt/{seq}/gt").mkdir(parents=True)
        (work / "trackers/app/data").mkdir(parents=True, exist_ok=True)
        np.savetxt(work / f"gt/{seq}/gt/gt.txt", gt, delimiter=",", fmt="%g")
        np.savetxt(work / f"trackers/app/data/{seq}.txt", np.array(rows), delimiter=",", fmt="%g")
        mine = Counter(r[0] for r in rows)
        real = Counter(gt[(gt[:, 6] == 1) & (gt[:, 7] == 1) & (gt[:, 8] >= MIN_VISIBLE)][:, 0].astype(int).tolist())
        errors += [mine[f] - real[f] for f in range(1, n + 1)]
        truth += [real[f] for f in range(1, n + 1)]
    out = {"tracking": track_eval(work, info), "seconds_per_frame": seconds / sum(info.values()), "frames": info}
    e = np.array(errors, float)
    out["count"] = {
        "mae": np.abs(e).mean(),
        "rmse": np.sqrt((e**2).mean()),
        "bias": e.mean(),
        "mean_people": np.mean(truth),
        "nmae": np.abs(e).mean() / np.mean(truth),
    }
    return json.loads(json.dumps(out, default=float))


def track_eval(work: Path, info: dict) -> dict:
    if not (DATA / "TrackEval").exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/JonathonLuiten/TrackEval", str(DATA / "TrackEval")])
        subprocess.run(["git", "-C", str(DATA / "TrackEval"), "checkout", "-q", TRACKEVAL_COMMIT], check=True)
    np.float, np.int = float, int  # TrackEval uses names that new NumPy versions removed. The maths is the same.
    sys.path.insert(0, str(DATA / "TrackEval"))
    import trackeval

    data = trackeval.datasets.MotChallenge2DBox(
        {
            "GT_FOLDER": str(work / "gt"),
            "TRACKERS_FOLDER": str(work / "trackers"),
            "SKIP_SPLIT_FOL": True,
            "SEQ_INFO": info,
            "BENCHMARK": "MOT17",
            "DO_PREPROC": True,
            "PRINT_CONFIG": False,
        }
    )
    quiet = {"PRINT_CONFIG": False}
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(quiet), trackeval.metrics.Identity(quiet)]
    ev = trackeval.Evaluator(
        {
            "USE_PARALLEL": False,
            "PRINT_RESULTS": False,
            "PRINT_CONFIG": False,
            "TIME_PROGRESS": False,
            "OUTPUT_SUMMARY": False,
            "OUTPUT_DETAILED": False,
            "PLOT_CURVES": False,
            "BREAK_ON_ERROR": True,
        }
    )
    res = ev.evaluate([data], metrics)[0]["MotChallenge2DBox"]["app"]
    out = {}
    for seq in [*info, "COMBINED_SEQ"]:
        r = res[seq]["pedestrian"]
        out[seq] = {k: 100 * float(np.mean(r["HOTA"][k])) for k in ("HOTA", "DetA", "AssA")}
        out[seq] |= {k: 100 * float(r["CLEAR"][k]) for k in ("MOTA", "CLR_Re", "CLR_Pr")}
        out[seq] |= {"IDF1": 100 * float(r["Identity"]["IDF1"]), "IDSW": int(r["CLEAR"]["IDSW"])}
    return out


def main() -> dict:
    return {"5fps": score(SEQS, 5), "09-5fps": score(["MOT17-09"], 5), "09-all": score(["MOT17-09"], EVERY_FRAME)}
