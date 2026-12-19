"""Parse and check the Channels and Pattern fields of multivariate answers."""
import re

from prompts.prompt_multi import CHANNEL_CATEGORIES, PATTERN_CATEGORIES, PATTERN_DICT

_NONE = {"", "none", "n/a", "na", "null", "-"}

PARTIAL_WORDING = re.compile(r"\bmulti[- ]?channel\b|\b(?:some|several|two) of the (?!two\b)(?:\w+ )?channels\b", re.I)
_MULTI_CHANNEL = re.compile(r"\bmulti[- ]?channel\b", re.I)
_SYSTEM_WIDE = re.compile(r"\bsystem[- ]?wide\b", re.I)


def channel_names(observation):
    """Channel names in a multivariate Observation string: '"col_0": [...]; "col_1": [...]'."""
    return re.findall(r'"([^"]+)"\s*:\s*\[', observation)


def channel_values(observation):
    """Values of each channel in a multivariate Observation string, as a list of lists; nan stays nan."""
    return [[float(v) for v in part.split(",") if v.strip()]
            for part in re.findall(r'"[^"]+"\s*:\s*\[([^\]]*)\]', observation)]


def _last_field(text, field):
    found = re.findall(r"\*{0,2}%s\*{0,2}\s*:\s*(.*)" % field, text)
    if not found:
        return ""
    value = re.sub(r"\\boxed\d*\s*\{([^}]*)\}", r"\1", found[-1])
    return value.strip(" `*.\t\r\n")


def parse_channels(text, names):
    """List of channel names; [] for None; None when a name is not in the Observation."""
    raw = _last_field(text, "Channels")
    if raw.lower() in _NONE:
        return []
    if raw.lower() in ("all", "all channels"):
        return list(names)
    by_lower = {n.lower(): n for n in names}
    out = []
    for part in re.split(r"[,;]", raw):
        part = part.strip(" `*.\"'[]()")
        if not part:
            continue
        name = by_lower.get(part.lower())
        if name is None:
            return None
        if name not in out:
            out.append(name)
    return out


def parse_pattern(text):
    """Pattern names, most prominent first: [] for None; an unknown name is kept as the raw string."""
    raw = _last_field(text, "Pattern")
    if raw.lower() in _NONE:
        return []
    by_lower = {k.lower(): k for k in PATTERN_DICT}
    out = []
    for part in re.split(r"\s*(?:[,;+]|\band\b)\s*", raw):
        part = part.strip(" `*.\"'[]()")
        if not part or part.lower() in _NONE:
            continue
        key = part.lower()
        if not key.endswith(" anomaly"):
            key += " anomaly"
        name = by_lower.get(key, part)
        if name not in out:
            out.append(name)
    return out


def normalize_answer(action, thought, channels, names):
    """(action, thought) with a Multi-Channel answer that lists every channel made System-wide."""
    if action == "Multi-Channel Anomaly" and channels and len(channels) == len(names):
        action = "System-wide Anomaly"
    if action == "System-wide Anomaly" and thought and not _SYSTEM_WIDE.search(thought):
        thought = _MULTI_CHANNEL.sub(lambda m: "System-wide" if m.group(0)[0] == "M" else "system-wide", thought)
    return action, thought


def check_fields(action, channels, pattern, names):
    """Normalise the fields for `action` and return (channels, patterns, reason)."""
    if action not in CHANNEL_CATEGORIES:
        return [], [], None
    reasons = []
    if channels is None:
        reasons.append("unknown_channel")
    elif not channels:
        reasons.append("missing_channels")
    else:
        n, total = len(channels), len(names)
        expected = {
            "Single-Channel Anomaly": n == 1,
            "Multi-Channel Anomaly": 2 <= n < total,
            "System-wide Anomaly": n == total,
        }.get(action, n >= 2)
        if not expected:
            reasons.append("channel_count")
    pattern = list(pattern or [])
    if action not in PATTERN_CATEGORIES:
        pattern = []
    elif not pattern or any(p not in PATTERN_DICT for p in pattern):
        reasons.append("invalid_pattern")
    return channels, pattern, "+".join(reasons) or None


def pattern_ids(patterns):
    """IDs of a Pattern list, in the same order."""
    return [PATTERN_DICT[p][0] for p in patterns or []]
