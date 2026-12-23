"""Finds numbers in text and tool results, with their kind, so 25 seconds, 0:25, #25 and 25 people never match."""

import re
import unicodedata

SMALL = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen"
).split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
VALUE = {w: i for i, w in enumerate(SMALL)} | {w: 20 + 10 * i for i, w in enumerate(TENS)}
VALUE |= {"dozen": 12, "couple": 2, "pair": 2, "twice": 2, "hundred": 100}
UNIT = {"h": 3600, "m": 60, "s": 1}
IDS = {"matching_people", "longest_stay_person", "person"}
# Text the AI wrote, and settings. They are not measurements.
NOT_EVIDENCE = {"object", "role", "reason", "warning", "note", "error", "name", "kind", "moments_checked"}


def _digits(text: str) -> str:
    """Number words to digits. A bare 'one' stays: it is often not a number ('no one', 'one of them')."""
    text = unicodedata.normalize("NFKC", text.lower())  # the AI writes '1 min' with a special narrow space
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"\ba (?=dozen|couple|pair|hundred)", "", text)
    text = re.sub(r"\b(only|just|exactly|is|was|at most|at least|about) (one|a single)\b", r"\1 1", text)
    text = re.sub(r"\bone (?=(?:hour|minute|min|second|sec)s?\b)", "1 ", text)
    tens = "|".join(TENS)
    text = re.sub(rf"\b({tens})[- ]({'|'.join(SMALL[1:10])})\b", lambda m: str(VALUE[m[1]] + VALUE[m[2]]), text)
    return re.sub(rf"\b({'|'.join(w for w in VALUE if w != 'one')})\b", lambda m: str(VALUE[m[1]]), text)


def find(text: str) -> set[tuple[str, float]]:
    """{(kind, value)}. Kinds: clock and span in seconds, id for #12, plain for the rest."""
    out: set[tuple[str, float]] = set()

    def take(pattern, kind, value):
        nonlocal text
        for m in re.finditer(pattern, text):
            out.add((kind, float(value(m))))
        text = re.sub(pattern, " ", text)

    text = _digits(text)
    take(r"(\d+):(\d\d)\b", "clock", lambda m: int(m[1]) * 60 + int(m[2]))
    take(r"#\s?(\d+)", "id", lambda m: m[1])
    part = r"(\d+(?:\.\d+)?)[ -]?"
    minutes, seconds = rf"{part}(?:minutes?|mins?|m)\b", rf"{part}(?:seconds?|secs?|s)\b"
    moment = r"\b(?:at|in the first|during the first) "  # 'at 45 seconds' is the moment 0:45, not a length
    take(rf"{moment}{minutes},?(?: and)? {seconds}", "clock", lambda m: float(m[1]) * 60 + float(m[2]))
    take(rf"{moment}{seconds}", "clock", lambda m: m[1])
    take(rf"{minutes},?(?: and)? {seconds}", "span", lambda m: float(m[1]) * 60 + float(m[2]))
    take(rf"{part}(?:hours?|hrs?|h)\b", "span", lambda m: float(m[1]) * 3600)
    take(minutes, "span", lambda m: float(m[1]) * 60)
    take(seconds, "span", lambda m: m[1])
    take(r"\d+(?:\.\d+)?", "plain", lambda m: m[0])
    return out


def evidence(result, key: str = "") -> set[tuple[str, float]]:
    """The numbers a tool measured."""
    if key in NOT_EVIDENCE or isinstance(result, bool) or result is None:
        return set()
    if isinstance(result, dict):
        return set().union(*(evidence(v, k) for k, v in result.items()))
    if isinstance(result, list):
        return set().union(*(evidence(v, key) for v in result))
    if isinstance(result, int | float):
        return {("id" if key in IDS else "plain", float(result))}
    return find(result)


def unsupported(answer: str, known: set[tuple[str, float]], names: list[str] = ()) -> list[str]:
    """Numbers in the answer that no tool measured. Area names such as 'Table 7' are not numbers."""
    for name in sorted(names, key=len, reverse=True):
        answer = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", answer, flags=re.I)
    ok = known | {("plain", float(round(v))) for kind, v in known if kind == "plain"}
    return sorted(f"{v:g} ({kind})" for kind, v in find(answer) - ok)
