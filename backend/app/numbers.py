"""Finds numbers in text and tool results, with their kind, so 25 seconds, 0:25, #25 and 25 people never match."""

import re
import unicodedata

SMALL = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen"
).split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
VALUE = {w: i for i, w in enumerate(SMALL)} | {w: 20 + 10 * i for i, w in enumerate(TENS)}
VALUE |= {
    "dozen": 12,
    "couple": 2,
    "pair": 2,
    "twice": 2,
    "trio": 3,
    "hundred": 100,
    "thousand": 1000,
    "million": 10**6,
}
PERSON = (
    "person|customer|guest|man|woman|child|kid|visitor|server|waiter|waitress|barista|staff|entry|exit|visit|purchase"
)
# Text the AI wrote, and settings. They are not measurements.
NOT_EVIDENCE = {"object", "role", "reason", "warning", "note", "error", "name", "kind", "moments_checked"}


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text.lower())  # the AI writes '1 min' with a special narrow space
    return re.sub(r"[\u2010-\u2015\u2212]", "-", text).replace("\u2019", "'")


def _digits(text: str) -> str:
    """Number words to digits. A 'one' stays if it can mean something else ('no one', 'one of them')."""
    text = clean(text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"\ba (?=dozen|couple|pair|trio|hundred|thousand|million)", "", text)
    text = re.sub(r"\b(only|just|exactly|is|was|at most|at least|about) (one|a single)\b", r"\1 1", text)
    text = re.sub(r"\ba single\b", "1", text)
    text = re.sub(r"\bone (?=(?:hour|minute|min|second|sec)s?\b)", "1 ", text)
    text = re.sub(
        rf"(?<!no )(?<!any )(?<!some )(?<!every )\bone (?=(?:(?!of|or|other)\w+ )?(?:{PERSON})\b)", "1 ", text
    )
    text = re.sub(r"(^|[.!?] )one (?!of|or|other|another|who|with|at|in|on)", r"\g<1>1 ", text)
    text = re.sub(r"\bhalf an? (?=hour|minute)", "0.5 ", text)
    text = re.sub(r"\ban? (?=hour|minute)", "1 ", text)
    tens = "|".join(TENS)
    text = re.sub(rf"\b({tens})[- ]({'|'.join(SMALL[1:10])})\b", lambda m: str(VALUE[m[1]] + VALUE[m[2]]), text)
    return re.sub(rf"\b({'|'.join(w for w in VALUE if w != 'one')})\b", lambda m: str(VALUE[m[1]]), text)


def scan(text: str) -> list[tuple[int, str, float]]:
    """[(position, kind, value)] in reading order. Times are in seconds.

    clock: 0:45. span: a length. at: 'at 45 seconds'. range: the ends of a searched part. id: #12. plain: the rest.
    """
    out = []

    def take(pattern, kind, value):
        nonlocal text
        for m in re.finditer(pattern, text):
            values = value(m)
            out.extend((m.start(), kind, float(v)) for v in (values if isinstance(values, tuple) else (values,)))
        text = re.sub(pattern, lambda m: " " * len(m[0]), text)

    text = re.sub(r"(\d+) and a half\b", r"\1.5", _digits(text))
    take(r"(\d+(?:\.\d+)?) ?(?:%|percent\b)", "percent", lambda m: m[1])
    take(r"\bhalf (?:of |the |a )", "percent", lambda m: 50)
    clock = r"(\d+):(\d\d)\b"
    both = lambda m: (int(m[1]) * 60 + int(m[2]), int(m[3]) * 60 + int(m[4]))  # noqa: E731
    take(rf"\b(?:between|from) {clock} (?:and|to|until) {clock}", "range", both)
    second = r"(?:seconds?|secs?|s)\b"
    take(rf"\b(?:between|from) (\d+)(?: ?{second})? (?:and|to) (\d+) ?{second}", "range", lambda m: (m[1], m[2]))
    take(r"(\d+):(\d\d)\b", "clock", lambda m: int(m[1]) * 60 + int(m[2]))
    take(r"#\s?(\d+)", "id", lambda m: m[1])
    part = r"(\d+(?:\.\d+)?)[ -]?"
    minutes, seconds = rf"{part}(?:minutes?|mins?|m)\b", rf"{part}(?:seconds?|secs?|s)\b"
    for kind, start in (("range", r"\bfirst "), ("at", r"\bat (?:(?:the|around|about|exactly|approximately) )*")):
        take(rf"{start}{minutes},?(?: and)? {seconds}", kind, lambda m: float(m[1]) * 60 + float(m[2]))
        take(rf"{start}{seconds}", kind, lambda m: m[1])
        take(rf"{start}{minutes}", kind, lambda m: float(m[1]) * 60)
    take(rf"{minutes},?(?: and)? {seconds}", "span", lambda m: float(m[1]) * 60 + float(m[2]))
    take(rf"{part}(?:hours?|hrs?|h)\b", "span", lambda m: float(m[1]) * 3600)
    take(minutes, "span", lambda m: float(m[1]) * 60)
    take(seconds, "span", lambda m: m[1])
    take(r"\d+(?:\.\d+)?", "plain", lambda m: m[0])
    return sorted(out)


def find(text: str) -> set[tuple[str, float]]:
    return {(kind, value) for _, kind, value in scan(text)}


def evidence(result, key: str = "") -> set[tuple[str, float]]:
    """The numbers a tool measured."""
    if key in NOT_EVIDENCE or isinstance(result, bool) or result is None:
        return set()
    if isinstance(result, dict):
        return set().union(*(evidence(v, k) for k, v in result.items()))
    if isinstance(result, list):
        return set().union(*(evidence(v, key) for v in result))
    if isinstance(result, int | float):
        return {("plain", float(result))}
    found = find(result)
    # the AI chose the part to search, so its ends are no proof that something happened then
    return {("range", v) for _, v in found} if key in ("from", "to") else found


def without_names(text: str, names: list[str]) -> str:
    """Area names such as 'Table 7' are not numbers. A name that is only a number stays in the check."""
    text = clean(text)
    for name in sorted(map(clean, names), key=len, reverse=True):
        if re.search(r"[^\W\d_]", name):
            text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", text)
    return text


def unsupported(answer: str, known: set[tuple[str, float]], names: list[str] = ()) -> list[str]:
    """Numbers in the answer that no tool measured."""
    answer = without_names(answer, names)
    ok = known | {("plain", float(round(v))) for kind, v in known if kind == "plain"}
    fits = {"at": ("clock", "span"), "range": ("range", "clock")}
    return sorted(f"{v:g} ({k})" for k, v in find(answer) if not any((x, v) in ok for x in fits.get(k, (k,))))
