"""One folder per video: video.mp4, meta.json, events.db. Delete the folder and all its data is gone."""

import json
import os
import re
import shutil
import sqlite3
import threading
import time
from pathlib import Path

DATA = Path(os.environ.get("DATA_DIR", Path(__file__).parent.parent / "data"))
UPLOAD_TTL_S = 24 * 3600
_lock = threading.Lock()


def folder(vid: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", vid):
        raise KeyError(vid)
    return DATA / vid


def load_meta(vid: str) -> dict:
    path = folder(vid) / "meta.json"
    if not path.exists():
        raise KeyError(vid)
    meta = json.loads(path.read_text("utf-8"))
    if expired(meta):
        shutil.rmtree(path.parent, ignore_errors=True)
        raise KeyError(vid)
    return meta


def expired(meta: dict, now: float | None = None) -> bool:
    """Visitor uploads live for 24 hours. Samples stay."""
    return not meta.get("sample") and (now or time.time()) - meta.get("created", 0) > UPLOAD_TTL_S


def update_meta(vid: str, **changes) -> dict:
    with _lock:
        path = folder(vid) / "meta.json"
        meta = json.loads(path.read_text("utf-8")) if path.exists() else {"id": vid}
        meta.update(changes)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta), "utf-8")
        tmp.replace(path)
        return meta


def connect(vid: str) -> sqlite3.Connection:
    con = sqlite3.connect(folder(vid) / "events.db")
    con.executescript(
        """CREATE TABLE IF NOT EXISTS boxes(t REAL, tid INTEGER, x1 REAL, y1 REAL, x2 REAL, y2 REAL);
        CREATE TABLE IF NOT EXISTS people(tid INTEGER PRIMARY KEY, clothing TEXT, best_t REAL);
        CREATE TABLE IF NOT EXISTS looks(tid INTEGER, second INTEGER, clothing TEXT);
        CREATE TABLE IF NOT EXISTS answers(question TEXT PRIMARY KEY, answer TEXT);"""
    )
    return con


def load_boxes(vid: str) -> list[tuple]:
    """All boxes as (t, tid, x1, y1, x2, y2), in time order. Coordinates are 0 to 1."""
    con = connect(vid)
    try:
        return con.execute("SELECT t, tid, x1, y1, x2, y2 FROM boxes ORDER BY t, tid").fetchall()
    finally:
        con.close()


def cached_answer(vid: str, question: str) -> dict | None:
    con = connect(vid)
    try:
        row = con.execute("SELECT answer FROM answers WHERE question=?", (question,)).fetchone()
        return json.loads(row[0]) if row else None
    finally:
        con.close()


def cache_answer(vid: str, question: str, answer: dict) -> None:
    con = connect(vid)
    with con:
        con.execute("INSERT OR REPLACE INTO answers VALUES(?,?)", (question, json.dumps(answer)))
    con.close()


def clear_answers(vid: str) -> None:
    con = connect(vid)
    with con:
        con.execute("DELETE FROM answers")
    con.close()


def list_samples() -> list[dict]:
    metas = [json.loads(p.read_text("utf-8")) for p in sorted(DATA.glob("*/meta.json"))]
    return [m for m in metas if m.get("sample")]


def uploads() -> int:
    """All visitor uploads of the last 24 hours, because older ones are deleted. Survives a restart."""
    metas = [json.loads(p.read_text("utf-8")) for p in DATA.glob("*/meta.json")]
    return sum(not m.get("sample") and not expired(m) for m in metas)


def jobs_since(oldest: float) -> int:
    """Uploads that wait or run now. Older ones are dead."""
    metas = [json.loads(p.read_text("utf-8")) for p in DATA.glob("*/meta.json")]
    return sum(
        m["status"] in ("queued", "working") and not m.get("sample") and m.get("created", 0) > oldest for m in metas
    )


def delete_expired(now: float | None = None) -> list[str]:
    """Delete visitor uploads older than 24 hours. Samples stay."""
    now = now or time.time()
    gone = []
    for path in DATA.glob("*/meta.json"):
        meta = json.loads(path.read_text("utf-8"))
        if expired(meta, now):
            shutil.rmtree(path.parent, ignore_errors=True)
            gone.append(meta["id"])
    return gone
