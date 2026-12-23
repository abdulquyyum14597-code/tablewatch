"""Asks the agent, and the same vision model with still frames only, the same questions. Needs GROQ_API_KEY.

The free limit is about 100 requests a day for each model. Answers are saved one by one, so run it again to continue.
"""

import base64
import hashlib
import inspect
import json
import os
import re
from pathlib import Path

import cv2
import groq
import numpy as np

from app import agent, events, numbers, store, tools

HERE = Path(__file__).parent
SAVED = HERE / "data" / "agent_answers.jsonl"
STILLS = 3  # the most pictures that Groq accepts in one request


def right(q: dict, answer: str, names: list[str] = ()) -> bool:
    """A number must be the first count (or time) in the answer. Words need one hit that is not denied."""
    text = numbers.without_names(answer, names)
    refused = "can't tell" in text or "cannot tell" in text
    if q.get("refuse"):
        return refused and " but " not in re.split("can't tell|cannot tell", text)[-1]
    if refused:
        return False
    denied = re.search(r"\b(no|not|none|nobody|neither|never)\b|n't\b", text)
    if "yes" in q.get("words", []):
        return text.startswith("yes") or (not denied and _said(q["words"], text))
    if any(re.search(rf"\b{re.escape(w)}", text) for w in q.get("not", [])):
        return False
    if _said(q.get("words", []), text):
        return True
    if "number" not in q:
        return False
    said = first_number(text, time="how many seconds" in q["question"].lower())
    if said is None and q["number"][0] == 0:
        return bool(denied)
    return said is not None and q["number"][0] <= said <= q["number"][1]


def _said(words: list[str], text: str) -> bool:
    return any(re.search(rf"(?<!not )(?<!n't )(?<!not a )\b{re.escape(w)}", text) for w in words)


def first_number(text: str, time: bool = False) -> float | None:
    kinds = ("at", "span", "clock") if time else ("plain",)
    return next((v for _, kind, v in numbers.scan(text) if kind in kinds), None)


def invented(q: dict, out: dict) -> bool:
    """A number that no tool returned. The app refuses these itself, so this checks that the promise holds."""
    known = set().union(*(numbers.evidence(s["result"]) for s in out["steps"])) if out["steps"] else set()
    return bool(numbers.unsupported(out["answer"], known | numbers.find(q["question"]), area_names(q["video"])))


def wrong_number(q: dict, answer: str) -> bool:
    """Says a wrong number and does not refuse. The same rule for both systems."""
    names = area_names(q["video"])
    text = numbers.without_names(answer, names)
    time = "how many seconds" in q["question"].lower()
    return "can't tell" not in text and first_number(text, time) is not None and not right(q, answer, names)


def area_names(vid: str) -> list[str]:
    return [z["name"] for z in store.load_meta(vid).get("zones", [])]


def still_times(question: str, duration: float) -> list[float]:
    """The frame at the asked time, or frames spread over the asked part."""
    times = {kind: v for kind, v in numbers.find(question)}
    if "at" in times:
        return [times["at"]]
    return np.linspace(0, times.get("range", duration - 1), STILLS).tolist()


def ask_stills(q: dict, client) -> dict:
    scene = tools.Scene(q["video"])
    times = still_times(q["question"], scene.meta["duration"])
    prompt = (
        f"Frames from one cafe video, at {', '.join(f'{t:.0f}' for t in times)} seconds. "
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
    agent.MAX_WAIT_S = 1000  # the daily limit gives one request back every 14.4 minutes
    agent.cached = lambda *_: None  # a saved demo answer must not count as a new one
    client = agent.make_client()
    models = f"{agent.TEXT_MODEL} + {tools.VISION_MODEL}"
    # an answer from older code must not count for this version
    code = {
        "agent": _hash(agent, numbers, tools, events),
        "stills": _hash(ask_stills, still_times),
    }
    SAVED.parent.mkdir(exist_ok=True)
    rows = [json.loads(ln) for ln in SAVED.read_text("utf-8").splitlines()] if SAVED.exists() else []
    done = {
        (r["id"], r["system"]): r
        for r in rows
        if r["models"] == models and r.get("code") == code[r["system"]] and r["question"] == _text(questions, r)
    }
    used_up = set()
    for q in questions:
        for system, call in (("stills", ask_stills), ("agent", lambda q, c: agent.ask(q["video"], q["question"], c))):
            if (q["id"], system) in done or system in used_up:
                continue
            row = {"id": q["id"], "system": system, "models": models, "question": q["question"], "code": code[system]}
            try:
                row["out"] = call(q, client)
            except agent.RateLimited:  # each model has its own limit
                used_up.add(system)
                continue
            except agent.Unavailable as e:
                if not isinstance(e.__cause__, groq.BadRequestError):
                    raise
                row["out"] = {"answer": "No answer: the AI service refused the request.", "steps": []}
            with SAVED.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            done[q["id"], system] = row
    if used_up:
        return {"not_run": f"stopped at the daily limit with {len(done)} of {2 * len(questions)} answers. Run it again"}
    out = {"models": models, "questions": len(questions), "wrong": []}
    for system in ("agent", "stills"):
        got = [(q, done[q["id"], system]["out"]) for q in questions]
        out[system] = {
            "right": np.mean([right(q, o["answer"], area_names(q["video"])) for q, o in got]).item(),
            "wrong_number": np.mean([wrong_number(q, o["answer"]) for q, o in got]).item(),
        }
        if system == "agent":
            out[system]["invented"] = np.mean([invented(q, o) for q, o in got]).item()
        out["wrong"] += [
            f"{system} {q['id']}: {o['answer']}" for q, o in got if not right(q, o["answer"], area_names(q["video"]))
        ]
    return out


def saved_scores() -> list[dict]:
    """Scores of the answers so far for the current code, for each system and model."""
    questions = {q["id"]: q for q in map(json.loads, (HERE / "questions.jsonl").read_text("utf-8").splitlines())}
    code = {"agent": _hash(agent, numbers, tools, events), "stills": _hash(ask_stills, still_times)}
    groups = {}
    for r in map(json.loads, SAVED.read_text("utf-8").splitlines()) if SAVED.exists() else []:
        q = questions.get(r["id"])
        if q and q["question"] == r["question"] and r.get("code") == code[r["system"]]:
            model = r["models"].split(" + ")[r["system"] == "stills"]
            groups.setdefault((r["system"], model), {})[r["id"]] = (q, r["out"])
    out = []
    for (system, model), got in sorted(groups.items()):
        ok = {i: right(q, o["answer"], area_names(q["video"])) for i, (q, o) in got.items()}
        wrong = sum(wrong_number(q, o["answer"]) for q, o in got.values())
        made_up = sum(invented(q, o) for q, o in got.values()) if system == "agent" else None
        out.append({"system": system, "model": model, "answered": len(got), "right": sum(ok.values())})
        out[-1] |= {"wrong_number": wrong, "invented": made_up, "failed": sorted(i for i in ok if not ok[i])}
    return out


def _hash(*parts) -> str:
    return hashlib.sha256("".join(map(inspect.getsource, parts)).encode()).hexdigest()[:12]


def _text(questions: list[dict], row: dict) -> str | None:
    return next((q["question"] for q in questions if q["id"] == row["id"]), None)


def self_check() -> None:
    q = {"number": [9, 13], "question": "How many people are in view at 45 seconds?"}
    assert right(q, "At 45 seconds, 11 people are in view.")
    assert right(q, "Eleven people are in view at 0:45.")
    assert not right(q, "#11 is in view with 3 people.")
    assert not right(q, "I can’t tell from this video. 11 would be a guess.")
    assert right({"refuse": True}, "I can't tell from this video.")
    assert right({"refuse": True}, "I see a tablet, but no food. I can't tell from this video.")
    assert not right({"refuse": True}, "I can't tell from this video, but it may be coffee.")
    assert right({"number": [1, 1], "words": ["one laptop"]}, "There is one laptop.")
    assert not right({"words": ["yes", "scarf"], "not": ["no one"]}, "No one wears a scarf.")
    ok = {
        "At 45\u202fseconds, nine people are visible in the frame.",
        "At the 45-second mark, 11 people are there.",
        "At 0:45 (45 seconds) there were 11 people",
        "At 4 minutes 45 seconds, 11 people",
        "In the first 45 seconds there are 11 people",
    }
    assert all(right(q, a) for a in ok)
    wait = {"number": [4, 7], "question": "After how many seconds did staff reach the table?"}
    assert all(right(wait, f"Staff reached Table 1 {t}.", ["Table 1"]) for t in ("after 5 seconds", "at 0:05"))
    none = {"number": [0, 0], "words": ["no dogs"], "question": "How many dogs?"}
    assert right(none, "No dog was seen.") and not right(none, "2 dogs, not 1.")
    scarf = {"words": ["yes", "scarf"], "not": ["no one"], "question": "Is anyone wearing a scarf?"}
    assert right(scarf, "Yes, #5 wears a scarf, and no one else does.") and right(scarf, "#5 wears a scarf.")
    denials = (
        "There is no scarf.",
        "None of them wear a scarf.",
        "I don't see a scarf.",
        "No, there is a scarf-like shawl.",
    )
    assert not any(right(scarf, a) for a in denials)
    assert not right({"words": ["black"], "question": "Colour?"}, "It is not black, it is red.")
    assert still_times(q["question"], 300) == [45] and still_times("In the first 30 seconds?", 300) == [0, 15, 30]
