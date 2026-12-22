"""Question in, checked answer out. The AI picks tools and explains. It never counts."""

import json
import os
import re

from app import store
from app.tools import SPECS, TOOLS, Scene, clock

TEXT_MODEL = os.environ.get("TEXT_MODEL", "openai/gpt-oss-120b")
MAX_STEPS = 5
CANNOT_TELL = "I can't tell from this video."
WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()


class RateLimited(Exception):
    pass


def numbers_in(text: str) -> set[float]:
    """Numbers in digits or words. Skips 'one', which is often not a number ('no one', 'one of them')."""
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.lower())
    out: set[float] = set()
    for m in re.finditer(r"\d+:\d\d|\d+(?:\.\d+)?", text):
        s = m[0]
        out.add(int(s.split(":")[0]) * 60 + int(s.split(":")[1]) if ":" in s else float(s))
    return out | {float(i) for i, w in enumerate(WORDS) if w != "one" and re.search(rf"\b{w}\b", text)}


def unsupported_numbers(answer: str, evidence: str) -> set[float]:
    """Numbers in the answer that no tool returned and the user did not say."""
    known = numbers_in(evidence)
    known |= {float(round(k)) for k in known}
    return numbers_in(answer) - known


def make_client():
    from groq import Groq

    return Groq(max_retries=1, timeout=40)


def system_prompt(scene: Scene) -> str:
    zones = ", ".join(f"{z['name']} ({z['kind']})" for z in scene.zones) or "none marked"
    return (
        "You answer a cafe owner's questions about one security video. "
        f"The video is {round(scene.meta['duration'])} seconds long. Areas: {zones}.\n"
        "Rules:\n"
        "- Call a tool for every fact. Never count, add, subtract or estimate yourself.\n"
        "- Copy numbers and times exactly as the tools give them.\n"
        "- Answer in one to three short, plain sentences, with no Markdown. Call people '#12', by their number.\n"
        "- If a result has a warning, a note that matters, or ai_judgement, say so in a few words.\n"
        f"- If the tools cannot answer, say: {CANNOT_TELL} Then say what is missing.\n"
        "- Do not identify anyone or guess ethnicity, religion or health."
    )


def _call(client, **kwargs):
    import groq

    try:
        return client.chat.completions.create(**kwargs)
    except groq.RateLimitError as e:
        raise RateLimited from e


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
    messages = [{"role": "system", "content": system_prompt(scene)}, {"role": "user", "content": question}]
    steps, evidence, proof, retried = [], [question], None, False
    text = CANNOT_TELL
    for _ in range(MAX_STEPS):
        r = _call(client, model=TEXT_MODEL, messages=messages, tools=SPECS, temperature=0, max_tokens=1500)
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
                proof = seen or proof
                evidence.append(json.dumps(result))
                steps.append({"tool": call.function.name, "args": call.function.arguments, "result": result})
                messages.append({"role": "tool", "tool_call_id": call.id, "content": evidence[-1]})
            continue
        text = (msg.content or "").strip() or CANNOT_TELL
        bad = unsupported_numbers(text, "\n".join(evidence))
        if not bad and (steps or CANNOT_TELL[:12] in text.replace("’", "'")):
            break
        text = CANNOT_TELL
        if retried:
            break
        retried = True
        problem = f"No tool returned these numbers: {sorted(bad)}." if bad else "You did not call a tool."
        messages += [
            {"role": "assistant", "content": msg.content or ""},
            {"role": "user", "content": f"{problem} Use the tools and answer again with only their numbers."},
        ]
    else:
        text = CANNOT_TELL
    if text == CANNOT_TELL:
        proof = None
    out = {
        "answer": text,
        "ai_judgement": any(s["result"].get("ai_judgement") for s in steps),
        "proof": proof and {**proof, "clock": clock(proof["t"])},
        "steps": steps,
    }
    store.cache_answer(vid, _key(question), out)
    return out


def run_tool(scene: Scene, name: str, arguments: str, client) -> tuple[dict, dict | None]:
    try:
        args = json.loads(arguments or "{}") or {}
        if name == "inspect_people":
            args["client"] = client
        return TOOLS[name](scene, **args)
    except (KeyError, TypeError, ValueError) as e:
        return {"error": f"The tool could not run: {type(e).__name__}"}, None
    except Exception as e:
        if type(e).__name__ == "RateLimitError":
            raise RateLimited from e
        raise
