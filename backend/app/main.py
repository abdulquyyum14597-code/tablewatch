"""HTTP API. Samples are public and read-only. An upload is reachable only with its random id."""

import asyncio
import os
import secrets
import shutil
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, StringConstraints

from app import agent, analyze, events, store
from app.tools import Scene

load_dotenv()
MAX_BYTES = 50 * 1024 * 1024
MAX_SECONDS = 60
UPLOADS_PER_DAY = int(os.environ.get("UPLOADS_PER_DAY", "3"))
ALL_UPLOADS_PER_DAY = int(os.environ.get("ALL_UPLOADS_PER_DAY", "20"))  # protects the free computing credit
QUESTIONS_PER_HOUR = int(os.environ.get("QUESTIONS_PER_HOUR", "20"))
_hits: dict[tuple, deque] = defaultdict(deque)
MAX_QUEUE = 3
JOB_TIMEOUT_S = 20 * 60
_one_job = threading.Semaphore(1)


@asynccontextmanager
async def lifespan(_):
    store.DATA.mkdir(parents=True, exist_ok=True)

    async def clean():
        while True:
            store.delete_expired()
            await asyncio.sleep(1800)

    task = asyncio.create_task(clean())
    yield
    task.cancel()


app = FastAPI(title="TableWatch", lifespan=lifespan)


@app.middleware("http")
async def refuse_large_bodies(request: Request, call_next):
    """Checked before the body is read. The server never reads more than the stated length."""
    if request.method in ("POST", "PUT"):
        size = request.headers.get("content-length", "")
        if not size.isdigit():
            return JSONResponse({"detail": "The request has no length."}, 411)
        if int(size) > MAX_BYTES + 100_000:
            return JSONResponse({"detail": "The file is larger than 50 MB."}, 413)
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def bad_input(_, e: RequestValidationError):
    """Does not repeat the input like FastAPI does, because NaN cannot be sent back as JSON."""
    return JSONResponse({"detail": [{"loc": x["loc"], "msg": x["msg"]} for x in e.errors()]}, 422)


# Added last, so it is the outer layer and refusals above carry its headers too.
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "http://localhost:3000").split(","),
    allow_methods=["GET", "POST", "PUT"],
    allow_headers=["Content-Type"],
)


def limit(request: Request, what: str, most: int, seconds: float) -> deque:
    """Counts one use. The caller can take it back with .pop() if nothing was used."""
    # shortcut: counts are in memory, so they reset on restart. Move to a database if there is more than one server.
    q, now = _hits[(what, request.client.host if request.client else "")], time.time()
    while q and now - q[0] > seconds:
        q.popleft()
    if len(q) >= most:
        raise HTTPException(429, f"Limit reached: {most} {what}. Please try again later.")
    q.append(now)
    return q


def meta_or_404(vid: str) -> dict:
    try:
        return store.load_meta(vid)
    except KeyError:
        raise HTTPException(404, "Video not found. Uploads are deleted after 24 hours.") from None


def ready_or_409(vid: str) -> dict:
    meta = meta_or_404(vid)
    if meta["status"] != "ready":
        raise HTTPException(409, "This video is not ready yet.")
    return meta


def run_job(vid: str) -> None:
    """Analyses one upload. On Modal this runs in its own container."""
    with _one_job:
        raw, video = store.folder(vid) / "raw", store.folder(vid) / "video.mp4"
        try:
            analyze.to_web_video(raw, video, MAX_SECONDS)
            raw.unlink()
            analyze.analyze(vid)
        except Exception as e:
            print("analysis failed", vid, repr(e))
            raw.unlink(missing_ok=True)
            store.update_meta(vid, status="failed", error="The video could not be analysed.")


def sync() -> None:
    """Fetches files that another container wrote. modal_app.py replaces this; one machine needs nothing."""


def start_job(vid: str) -> None:
    """modal_app.py replaces this with a job in its own container."""
    threading.Thread(target=run_job, args=(vid,), daemon=True).start()


Share = Annotated[float, Field(ge=-0.01, le=1.01)]  # of the picture width or height; the site can be off by rounding


class Zone(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]
    kind: Literal["table", "counter", "door"]
    poly: list[tuple[Share, Share]] = Field(min_length=3, max_length=12)


class Setup(BaseModel):
    zones: list[Zone] = Field(max_length=20)
    staff: list[int] = Field(default=[], max_length=10)
    roles: dict[int, Literal["staff", "customer"]] = Field(default={}, max_length=200)


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=300)


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/videos")
def videos():
    store.delete_expired()
    return [m for m in store.list_samples() if m["status"] == "ready"]


@app.post("/api/videos", status_code=201)
def upload(request: Request, file: UploadFile):
    store.delete_expired()
    if (file.size or 0) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 50 MB.")
    sync()
    if store.jobs_since(time.time() - JOB_TIMEOUT_S) >= MAX_QUEUE:
        raise HTTPException(503, "Several videos are being analysed. Please try again in a few minutes.")
    if store.uploads() >= ALL_UPLOADS_PER_DAY:
        raise HTTPException(503, "All free uploads for today are used up. Please try again tomorrow or open a sample.")
    used = limit(request, "uploads per day", UPLOADS_PER_DAY, 86400)
    vid = secrets.token_urlsafe(16)
    folder = store.folder(vid)
    name = Path(file.filename or "My video").stem[:60]
    meta = store.update_meta(vid, name=name, sample=False, created=time.time(), status="queued", progress=0)
    raw = folder / "raw"
    try:
        size = 0
        with raw.open("wb") as f:
            while chunk := file.file.read(1 << 20):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, "The file is larger than 50 MB.")
                f.write(chunk)
        with raw.open("rb") as f:
            if not analyze.is_video(f.read(12)):
                raise ValueError("not a video")
        duration, *_ = analyze.probe(raw)
        if duration > MAX_SECONDS + 1:
            raise HTTPException(413, f"The video is longer than {MAX_SECONDS} seconds. Cut it shorter and try again.")
        analyze.frame_at(raw, 0)  # a damaged file can still have a readable header
    except HTTPException:
        shutil.rmtree(folder, ignore_errors=True)
        used.pop()
        raise
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        used.pop()
        raise HTTPException(415, "This file is not a readable video.") from None
    start_job(vid)
    return meta


@app.get("/api/videos/{vid}")
def video_info(vid: str):
    meta = meta_or_404(vid)
    if meta["status"] in ("queued", "working"):
        sync()
        meta = meta_or_404(vid)
    if meta["status"] in ("queued", "working") and time.time() - meta["created"] > JOB_TIMEOUT_S:
        return store.update_meta(vid, status="failed", error="The analysis stopped before it finished.")
    if meta["status"] != "ready":
        return meta
    scene = Scene(vid)
    zones = [{**z, "events": events.zone_events(scene.boxes, scene.staff, z)} for z in scene.zones]
    return {**meta, "zones": zones, "staff_ids": sorted(scene.staff & scene.people), "people": sorted(scene.people)}


@app.get("/api/videos/{vid}/file")
def video_file(vid: str):
    ready_or_409(vid)
    return FileResponse(store.folder(vid) / "video.mp4", media_type="video/mp4")


@app.get("/api/videos/{vid}/boxes")
def boxes(vid: str):
    """All boxes for drawing over the video: {time: [[id, x1, y1, x2, y2], ...]}"""
    ready_or_409(vid)
    out: dict[float, list] = defaultdict(list)
    for t, tid, *xy in Scene(vid).boxes:
        out[t].append([tid, *(round(v, 4) for v in xy)])
    return out


@app.put("/api/videos/{vid}/setup")
def setup(vid: str, body: Setup):
    if ready_or_409(vid).get("sample"):
        raise HTTPException(403, "Sample videos cannot be changed.")
    store.update_meta(vid, **body.model_dump(mode="json"))
    store.clear_answers(vid)
    return video_info(vid)


@app.post("/api/videos/{vid}/ask")
def ask(vid: str, body: Question, request: Request):
    ready_or_409(vid)
    if hit := agent.cached(vid, body.question):  # free, so it works even when the AI limit is used up
        return hit
    if not os.environ.get("GROQ_API_KEY"):  # see .env.example
        raise HTTPException(503, "New questions are switched off on this server. The timeline still works.")
    limit(request, "questions per hour", QUESTIONS_PER_HOUR, 3600)
    try:
        return agent.ask(vid, body.question)
    except agent.RateLimited:
        raise HTTPException(
            429, "The free AI limit is used up for now. Please try again later. The timeline still works."
        ) from None
    except agent.Unavailable:
        raise HTTPException(503, "The AI service did not give an answer. Please try again.") from None
