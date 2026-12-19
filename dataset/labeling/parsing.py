"""Parse the Thought and Action of a model answer, also when it strays from the requested format."""
import re

_BOX = re.compile(r"\\boxed\s*(?:\{\s*(\d)\s*\}|(\d))?\s*(?:\{([^{}]*)\}|:[ \t]*([^\n]*))")
_THOUGHT = re.compile(
    r"\*{0,2}Thought\*{0,2}\s*:\s*(.*?)"
    r"(?=(?:\n\s*|\}\s*)(?:\*{0,2}(?:Action|Channels|Pattern)\*{0,2}\s*:|\\boxed)|\Z)", re.S)
_ACTION_LINE = re.compile(r"\*{0,2}Action\*{0,2}\s*:\s*(.*)")


def _boxes(text):
    out = []
    for m in _BOX.finditer(text):
        content = m.group(3) if m.group(3) is not None else m.group(4)
        out.append((m.start(), m.group(1) or m.group(2) or "", content.strip()))
    return out


def _clean_thought(text):
    text = text.strip()
    text = re.sub(r"^\\boxed\s*(?:\{\s*1\s*\}|1)?\s*[{:]\s*", "", text)
    text = re.sub(r"\}\s*$", "", text)
    text = re.sub(r"^\*{0,2}Thought\*{0,2}\s*:\s*", "", text)
    return text.strip()


def parse_thought(res):
    """The Thought text, or "" when the answer has none."""
    starts = [m.start() for m in re.finditer(r"\*{0,2}Thought\*{0,2}\s*:", res)]
    thought = _clean_thought(_THOUGHT.match(res, starts[-1]).group(1)) if starts else ""
    if not thought:
        for _, num, content in reversed(_boxes(res)):
            if num == "1":
                thought = _clean_thought(content)
                break
    for start in reversed(starts[:-1]):
        if thought:
            break
        thought = _clean_thought(_THOUGHT.match(res, start).group(1))
    return thought


def parse_action(res, names):
    """The answered category, spelled exactly as in `names`."""
    lookup = {n.lower(): n for n in names}

    def canon(s):
        s = re.sub(r"\\boxed\s*(?:\{\s*\d\s*\}|\d)?", "", s)
        s = s.strip(" {}[]`*.:\"'\t\r\n")
        s = re.sub(r"^\d+\s*[.:)]\s*", "", s)
        low = s.lower()
        return lookup.get(low) or lookup.get(low + " anomaly") or lookup.get(low + " sequence") or ""

    cands = [(pos, content) for pos, num, content in _boxes(res) if num != "1"]
    for m in _ACTION_LINE.finditer(res):
        tail = m.group(1).strip()
        cands.append((m.start(), tail))
        cands.append((m.start(), re.sub(r"^\\boxed\s*(?:\{\s*\d\s*\}|\d)?\s*\{\s*\}\s*", "", tail)))
    cands.sort(key=lambda c: c[0])
    for _, text in reversed(cands):
        name = canon(text)
        if name:
            return name
    return cands[-1][1] if cands else ""
