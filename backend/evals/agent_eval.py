"""Asks the agent, and the same vision model with still frames only, the same questions. Needs GROQ_API_KEY.

The free limit is about 100 requests a day for each model. Answers are saved one by one, so run it again to continue.
"""

import base64
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np

from app import agent, numbers, tools

HERE = Path(__file__).parent
SAVED = HERE / "data" / "agent_answers.jsonl"
STILLS = 3  # the most pictures that Groq accepts in one request


def right(q: dict, answer: str) -> bool:
    """A number must be the first count or time in the answer. Words need one hit and no forbidden word."""
    text = answer.lower().replace("’", "'")
    refused = "can't tell" in text or "cannot tell" in text
    if q.get("refuse"):
        return refused
    if refused:
        return False
    if any(re.search(rf"\b{re.escape(w)}", text) for w in q.get("not", [])):
        return False
    if any(re.search(rf"\b{re.escape(w)}", text) for w in q.get("words", [])):
        return True
    said = first_number(text)
    return "number" in q and said is not None and q["number"][0] <= said <= q["number"][1]


def first_number(text: str) -> float | None:
    for word in re.sub(r"#\s?\d+|\bat \d+ seconds|\b(at|around) \d+:\d\d", " ", text).replace("-", " ").split():
        if found := numbers.find(word):
            return min(v for _, v in found)
    return None


def invented(q: dict, out: dict) -> bool:
    """A number that no tool returned. With still frames only, a wrong number counts as invented."""
    if "steps" in out:
        known = set().union(*(numbers.evidence(s["result"]) for s in out["steps"])) if out["steps"] else set()
        names = [z["name"] for z in tools.Scene(q["video"]).zones]
        return bool(numbers.unsupported(out["answer"], known | numbers.find(q["question"]), names))
    return "number" in q and first_number(out["answer"].lower()) is not None and not right(q, out["answer"])


def ask_stills(q: dict, client) -> dict:
    scene = tools.Scene(q["video"])
    times = np.linspace(0, scene.meta["duration"] - 1, STILLS)
    prompt = (
        f"These are {STILLS} frames from one cafe video, at {', '.join(f'{t:.0f}' for t in times)} seconds. "
        f"Faces are blurred on purpose. Question: {q['question']}\nAnswer in one to three short sentences. "
        f"If you cannot answer, say: {agent.CANNOT_TELL}"
    )
    content = [{"type": "text", "text": prompt}]
    for t in times:
        img = tools.frame_at(scene.video, float(t))
        h, w = img.shape[:2]
        people = [(b[0] * w, b[1] * h, b[2] * w, b[3] * h) for b in (p["box"] for p in scene.boxes_at(float(t)))]
        jpg = cv2.imencode(".jpg", tools.blur_faces(img, people), [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
        url = "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()
        content.append({"type": "image_url", "image_url": {"url": url}})
    messages = [{"role": "user", "content": content}]
    r = agent._call(client, model=tools.VISION_MODEL, messages=messages, temperature=0, max_tokens=2000)
    return {"answer": r.choices[0].message.content or ""}


def main() -> dict:
    questions = [json.loads(ln) for ln in (HERE / "questions.jsonl").read_text("utf-8").splitlines()]
    if not os.environ.get("GROQ_API_KEY"):
        return {"not_run": f"no GROQ_API_KEY. {len(questions)} questions are ready"}
    agent.BACKUP_MODEL = ""  # the scores belong to one model
    agent.cached = lambda *_: None  # a saved demo answer must not count as a new one
    client = agent.make_client()
    models = f"{agent.TEXT_MODEL} + {tools.VISION_MODEL}"
    SAVED.parent.mkdir(exist_ok=True)
    rows = [json.loads(ln) for ln in SAVED.read_text("utf-8").splitlines()] if SAVED.exists() else []
    done = {(r["id"], r["system"]): r for r in rows if r["models"] == models and r["question"] == _text(questions, r)}
    try:
        for q in questions:
            for system, call in (
                ("agent", lambda q=q: agent.ask(q["video"], q["question"], client)),
                ("stills", lambda q=q: ask_stills(q, client)),
            ):
                if (q["id"], system) in done:
                    continue
                row = {"id": q["id"], "system": system, "models": models, "question": q["question"], "out": call()}
                with SAVED.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                done[q["id"], system] = row
    except agent.RateLimited:
        return {"not_run": f"stopped at the daily limit with {len(done)} of {2 * len(questions)} answers. Run it again"}
    out = {"models": models, "questions": len(questions), "wrong": []}
    for system in ("agent", "stills"):
        got = [(q, done[q["id"], system]["out"]) for q in questions]
        out[system] = {
            "right": np.mean([right(q, o["answer"]) for q, o in got]).item(),
            "invented": np.mean([invented(q, o) for q, o in got]).item(),
        }
        out["wrong"] += [f"{system} {q['id']}: {o['answer']}" for q, o in got if not right(q, o["answer"])]
    return out


def _text(questions: list[dict], row: dict) -> str | None:
    return next((q["question"] for q in questions if q["id"] == row["id"]), None)


def self_check() -> None:
    q = {"number": [9, 13], "question": "How many people are in view at 45 seconds?"}
    assert right(q, "At 45 seconds, 11 people are in view.")
    assert right(q, "Eleven people are in view at 0:45.")
    assert not right(q, "#11 is in view with 3 people.")
    assert not right(q, "I can’t tell from this video. 11 would be a guess.")
    assert right({"refuse": True}, "I can't tell from this video.")
    assert right({"number": [1, 1], "words": ["one laptop"]}, "There is one laptop.")
    assert not right({"words": ["yes", "scarf"], "not": ["no one"]}, "No one wears a scarf.")
