"""Question in, checked answer out. The AI picks tools and explains. It never counts."""

import json
import os
import re
import time

from app import numbers, store
from app.tools import SPECS, TOOLS, Scene, clock

TEXT_MODEL = os.environ.get("TEXT_MODEL", "openai/gpt-oss-120b")
BACKUP_MODEL = os.environ.get("BACKUP_MODEL", "openai/gpt-oss-20b")  # has its own daily limit
MAX_STEPS = 5
MAX_WAIT_S = 15  # a visitor waits this long for a limit per minute
CANNOT_TELL = "I can't tell from this video."


class RateLimited(Exception):
    pass


class Unavailable(Exception):
    pass


def make_client():
    from groq import Groq

    return Groq(max_retries=0, timeout=40)


def system_prompt(scene: Scene) -> str:
    zones = ", ".join(f"{z['name']} ({z['kind']})" for z in scene.zones) or "none marked"
    return (
        "You answer a cafe owner's questions about one security video. "
        f"The video is {round(scene.meta['duration'])} seconds long. Areas: {zones}.\n"
        "Rules:\n"
        "- Call a tool for every fact. Never count, add, subtract or estimate yourself.\n"
        "- Copy numbers and times exactly as the tools give them.\n"
        "- For a total over all doors, call zone_stats without a zone and use all_doors.\n"
        "- Answer in one to three short sentences, with no Markdown.\n"
        "- Never reply with only a number: say what it counts or measures.\n"
        "- Tools may name a person with a label. Copy it as it is, or say 'the guest' or 'staff'.\n"
        "- If a result has a warning, a note that matters, or ai_judgement, say so in a few words.\n"
        f"- If the tools cannot answer, say: {CANNOT_TELL} Then say what is missing.\n"
        "- Do not identify anyone or guess ethnicity, religion or health."
    )


def _call(client, **kwargs):
    import groq

    for left in (3, 2, 1, 0):
        try:
            return client.chat.completions.create(**kwargs)
        except groq.RateLimitError as e:
            wait = float(e.response.headers.get("retry-after") or 999)
            if left and wait <= MAX_WAIT_S:  # the limit for this minute, not for the day
                time.sleep(wait + 0.5)
                continue
            if kwargs["model"] == TEXT_MODEL and BACKUP_MODEL:
                return _call(client, **{**kwargs, "model": BACKUP_MODEL})
            raise RateLimited from e
        except (groq.APIConnectionError, groq.InternalServerError) as e:
            if left < 3:
                raise Unavailable from e
        except groq.APIError as e:
            raise Unavailable from e


def _key(question: str) -> str:
    return " ".join(question.lower().split()).rstrip("?!. ")


def cached(vid: str, question: str) -> dict | None:
    hit = store.cached_answer(vid, _key(question))
    return hit and {**hit, "cached": True}


def ask(vid: str, question: str, client=None) -> dict:
    if hit := cached(vid, question):
        return hit
    client = client or make_client()
    scene = Scene(vid)
    names = [z["name"] for z in scene.zones]
    messages = [{"role": "system", "content": system_prompt(scene)}, {"role": "user", "content": question}]
    steps, known, proofs, retried = [], set(), [], False
    text, refused, backup = CANNOT_TELL, True, False
    for _ in range(MAX_STEPS):
        r = _call(client, model=TEXT_MODEL, messages=messages, tools=SPECS, temperature=0, max_tokens=1500)
        backup |= getattr(r, "model", None) == BACKUP_MODEL
        msg = r.choices[0].message
        if msg.tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [c.model_dump() for c in msg.tool_calls],
                }
            )
            for call in msg.tool_calls:
                result, seen = run_tool(scene, call.function.name, call.function.arguments, client)
                proofs += [{**seen, "numbers": numbers.evidence(result)}] if seen else []
                known |= numbers.evidence(result)
                steps.append({"tool": call.function.name, "args": call.function.arguments, "result": result})
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
            continue
        text = (msg.content or "").strip() or CANNOT_TELL
        refused = text.replace("’", "'").startswith(CANNOT_TELL[:12])
        bad = numbers.unsupported(text, known, names)
        measured = any("error" not in s["result"] for s in steps)
        if not bad and (measured or (refused and (steps or retried))):
            break
        gave_up = refused and not bad  # without trying a tool, so it gets one more chance
        refused = True
        text = CANNOT_TELL
        if retried:
            break
        retried = True
        problem = f"No tool returned these numbers: {bad}." if bad else "No tool gave a result."
        problem = "You have not tried a tool yet." if gave_up else problem
        messages += [
            {"role": "assistant", "content": msg.content or ""},
            {"role": "user", "content": f"{problem} Use the tools and answer again with only their numbers."},
        ]
    else:
        text, refused = CANNOT_TELL, True
    proof = None if refused else pick_proof(scene, proofs, text)
    out = {
        "answer": text,
        "ai_judgement": any(s["result"].get("ai_judgement") for s in steps),
        "proof": proof and {**proof, "clock": clock(proof["t"])},
        "steps": steps,
    }
    now = store.load_meta(vid)
    same_setup = all(now.get(k) == scene.meta.get(k) for k in ("zones", "staff", "roles"))
    # a weaker answer from the backup model must not stay after the main model is back
    if same_setup and not refused and not backup and not any("error" in s["result"] for s in steps):
        store.cache_answer(vid, _key(question), out)
    return out


def pick_proof(scene: Scene, proofs: list[dict], text: str) -> dict | None:
    """The moment that the answer talks about: a time it states, an area it names, then the kind of area or event."""
    found = numbers.find(numbers.without_names(text, [z["name"] for z in scene.zones]))
    clocks = {v for kind, v in found if kind in ("clock", "at")}
    counts = {x for x in found if x[0] == "plain"}
    kinds = {z["name"]: z["kind"] for z in scene.zones}
    said = text.lower()
    event = {
        "entry": bool(re.search(r"\b(came|come|enter\w*|entries|arrived)\b", said)),
        "exit": bool(re.search(r"\b(left|leave|went out|exit\w*)\b", said)),
    }
    best, top = None, -1
    for p in proofs:
        measured = 0.5 * bool(counts & p.get("numbers", set()))  # this tool gave a count in the answer
        for m in [p, *p.get("others", [])]:
            area = m.get("area", "\0")
            score = 4 * (int(m["t"]) in clocks) + 2 * (area.lower() in said) + (kinds.get(area, "\0") in said)
            score += event.get(m.get("event"), False) + measured
            if score > top or (score == top and m is p):
                best, top = m, score
    if best is None:
        return None
    return {"t": best["t"], "boxes": best["boxes"] if "boxes" in best else scene.boxes_at(best["t"])}


def run_tool(scene: Scene, name: str, arguments: str, client) -> tuple[dict, dict | None]:
    try:
        args = {k: v for k, v in (json.loads(arguments or "{}") or {}).items() if v is not None}
        if max(float(args.get("start", 0)), float(args.get("time", 0))) > scene.meta["duration"]:
            return {"error": "That is after the end of the video.", "video_ends": clock(scene.meta["duration"])}, None
        if name == "inspect_people":
            args["see"] = lambda **kw: _call(client, **kw)
        result, seen = TOOLS[name](scene, **args)
        if "error" not in result and ("start" in args or "end" in args):
            result["from"], result["to"] = map(clock, scene.window(args.get("start"), args.get("end")))
        return result, seen
    except (AttributeError, KeyError, TypeError, ValueError) as e:
        return {"error": f"The tool could not run: {type(e).__name__}"}, None
