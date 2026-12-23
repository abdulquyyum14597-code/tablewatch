"""Runs the backend on Modal: a small web container, and one job for each upload.

Deploy (from backend/):  FRONTEND_URL=https://your-app.vercel.app uvx modal deploy modal_app.py
Copy the samples once:   uvx modal volume put tablewatch-data data/<sample id> /<sample id>
Secret "tablewatch":     GROQ_API_KEY
"""

import asyncio
import os
import threading
import time
from pathlib import Path

import modal

BACKEND = Path(__file__).parent
WARM_UP = (
    "from ultralytics import YOLO, YOLOE; YOLO('yolo26m.pt'); YOLO('yolo26n-pose.pt'); "
    "YOLOE('yoloe-26s-seg.pt').set_classes(['cup'])"
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install_from_requirements(str(BACKEND / "requirements.txt"))
    .workdir("/root")
    .run_commands(f'python -c "{WARM_UP}"')  # model files are in the image, not downloaded for a visitor
    .env({"DATA_DIR": "/data", "CORS_ORIGINS": os.environ.get("FRONTEND_URL", "http://localhost:3000")})
    .add_local_dir(BACKEND / "app", "/root/app", ignore=["__pycache__"])
)
app = modal.App("tablewatch-api", image=image)
volume = modal.Volume.from_name("tablewatch-data", create_if_missing=True)


CORES = 8


# shortcut: processors only, because Modal wants a payment card for a GPU. Use gpu="T4" when there is one.
@app.function(cpu=CORES, memory=4096, volumes={"/data": volume}, max_containers=1, timeout=1200, scaledown_window=10)
def video_job(vid: str):
    import torch

    from app.main import run_job

    torch.set_num_threads(CORES)

    volume.reload()
    run_job(vid)
    volume.commit()


@app.function(volumes={"/data": volume}, schedule=modal.Period(hours=1))
def delete_expired():
    from app import store

    volume.reload()
    store.delete_expired()
    volume.commit()


@app.function(
    volumes={"/data": volume},
    secrets=[modal.Secret.from_name("tablewatch")],
    cpu=(0.5, 2.0),
    memory=(1536, 4096),
    max_containers=1,  # keeps the free credit safe, and the visitor limits are in memory
    scaledown_window=120,
    timeout=600,
)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def api():
    from app import main

    one, busy, last = threading.Lock(), threading.Event(), [0.0]

    def start_job(vid: str) -> None:
        volume.commit()
        video_job.spawn(vid)

    def sync() -> None:
        """The volume looks empty while it reloads, so new requests wait, and it reloads at most every 4 seconds."""
        with one:
            if time.monotonic() - last[0] < 4:
                return
            busy.set()
            try:
                volume.commit()
                volume.reload()
            except RuntimeError as e:  # a visitor is watching a video, so a file is open. The next check tries again.
                print("volume busy", e)
            finally:
                last[0] = time.monotonic()
                busy.clear()

    main.start_job, main.sync = start_job, sync

    async def with_visitor_address(scope, receive, send):
        """The proxy adds the visitor's address last. Earlier ones come from the visitor and can be fake."""
        sent = dict(scope.get("headers", [])).get(b"x-forwarded-for", b"").decode()
        if sent:
            scope = {**scope, "client": (sent.split(",")[-1].strip(), 0)}
        while busy.is_set():
            await asyncio.sleep(0.05)
        await main.app(scope, receive, send)

    return with_visitor_address
