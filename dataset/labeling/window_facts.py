"""What a multivariate window shows at its anomalous time steps, and the answer that follows from it.

Used by fix_with_llm.py --ids: the model is given these facts and the answer, and writes the Thought.
"""
import math
import re
import statistics

from dataset.labeling.multi_fields import channel_names
from prompts.prompt_uni import anomaly_indices

TELEMETRY_FIRST = {"Spacecraft-NASA_SMAP", "Spacecraft-NASA_MSL"}


def _raw_values(observation):
    return [[v.strip() for v in part.split(",") if v.strip()]
            for part in re.findall(r'"[^"]+"\s*:\s*\[([^\]]*)\]', observation)]


def _num(raw):
    """A value as written in the Observation, shortened to 6 significant digits."""
    short = "%.6g" % float(raw)
    return raw if len(raw) <= len(short) or "e" in short else short


def _ch(name, cap=False):
    """How a channel is called in the facts: "channel 7" for a numbered channel, else its name."""
    if not name.isdigit():
        return name
    return ("Channel %s" if cap else "channel %s") % name


def _list(items, limit=8):
    items = list(items)
    if len(items) > limit:
        return ", ".join(items[:limit]) + " and %d more" % (len(items) - limit)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _shape(c, mask, lo, hi):
    """Pattern of a channel whose values leave their usual range over one run of time steps."""
    ms = set(mask)
    ins = [c[j] for j in mask]
    if len(set(ins)) == 1 and ins[0] in (0.0, -1.0) and ins[0] < lo:
        return "Dropout Anomaly"
    steps = [abs(c[j + 1] - c[j]) for j in range(len(c) - 1) if j not in ms and j + 1 not in ms]
    typical = statistics.median(steps) if steps else 0.0
    j0 = mask[0]
    abrupt = j0 > 0 and abs(c[j0] - c[j0 - 1]) > max(3 * typical, 0.0)
    returns = mask[-1] < len(c) - 1 and lo <= c[mask[-1] + 1] <= hi
    if returns:
        if len(mask) <= 3:
            return "Spike Anomaly"
        return "Temporary Level Shift Anomaly" if abrupt else "Bump/Dip Anomaly"
    return "Level Shift Anomaly" if abrupt else "Drift Anomaly"


def _how(pattern, name, c, mask, raw):
    first, last = _num(raw[mask[0]]), _num(raw[mask[-1]])
    return {
        "Drift Anomaly": "%s keeps moving gradually, from %s at index %d to %s at index %d, with no step, and does "
                         "not come back before the window ends" % (name, first, mask[0], last, mask[-1]),
        "Level Shift Anomaly": "%s steps from %s at index %d to %s at index %d and stays at the new level"
                               % (name, _num(raw[mask[0] - 1]), mask[0] - 1, first, mask[0]),
        "Spike Anomaly": "%s jumps to %s at index %d and returns right after" % (name, first, mask[0]),
        "Temporary Level Shift Anomaly": "%s steps to a new level at index %d and steps back after index %d"
                                         % (name, mask[0], mask[-1]),
        "Bump/Dip Anomaly": "%s moves gradually away from its level from index %d and returns after index %d"
                            % (name, mask[0], mask[-1]),
        "Dropout Anomaly": "%s falls to %s at indices %d-%d" % (name, first, mask[0], mask[-1]),
    }[pattern]


def expected(src):
    """dict(action, channels, pattern, text) for a multivariate source record, or None when not covered."""
    obs = src["Observation"]
    names, raw = channel_names(obs), _raw_values(obs)
    if not names or len(names) != len(raw):
        return None
    vals = [[float(v) for v in c] for c in raw]
    if any(math.isnan(v) for c in vals for v in c):
        return None
    length = min(len(c) for c in vals)
    mask = [j for j, m in enumerate(src.get("MaskLabel") or []) if m and j < length]
    if not mask or len(mask) == length or mask[-1] - mask[0] + 1 != len(mask):
        return None
    ms, where = set(mask), anomaly_indices(src["MaskLabel"])
    steps = "index %d" % mask[0] if len(mask) == 1 else "indices %s" % where
    every = steps if len(mask) == 1 else "every one of " + steps
    lines = ["The anomalous time step is %s." % steps if len(mask) == 1 else "The anomalous time steps are %s." % steps]
    if mask[0] == 0:
        lines.append("The window starts at index 0, so the time steps before it are not visible.")
    if mask[-1] == length - 1:
        lines.append("The window ends at index %d, so the time steps after it are not visible." % (length - 1))

    rows = []
    for n, c, r in zip(names, vals, raw):
        out = [v for j, v in enumerate(c) if j not in ms]
        lo, hi, med = min(out), max(out), statistics.median(out)
        ins = [c[j] for j in mask]
        dev = abs(statistics.mean(ins) - med) / ((hi - lo) or 1.0)
        rows.append(dict(name=n, c=c, raw=r, lo=lo, hi=hi, med=med, dev=dev, const=len(set(c)) == 1,
                         beyond=max(ins) > hi or min(ins) < lo))

    beyond = sorted((row for row in rows if row["beyond"]), key=lambda row: -row["dev"])
    if beyond:
        patterns = []
        for row in beyond:
            row["pattern"] = _shape(row["c"], mask, row["lo"], row["hi"])
            if row["pattern"] not in patterns:
                patterns.append(row["pattern"])
            lines.append("At these time steps %s; its values there (%s to %s) are outside the range it has at the "
                         "other time steps (%s to %s)." % (
                             _how(row["pattern"], row["name"], row["c"], mask, row["raw"]),
                             _num(row["raw"][mask[0]]), _num(row["raw"][mask[-1]]),
                             "%g" % row["lo"], "%g" % row["hi"]))
        others = [row["name"] for row in rows if not row["beyond"]]
        if others:
            lines.append("Every other channel (%s) stays within its usual range at these time steps." % _list(others))
        chans = [row["name"] for row in beyond]
        action = ("System-wide Anomaly" if len(chans) == len(names) else
                  "Single-Channel Anomaly" if len(chans) == 1 else "Multi-Channel Anomaly")
        return _done(action, chans, patterns, lines)

    for row in rows:
        if row["const"]:
            continue
        at = [row["raw"][j] for j in mask]
        at_text = "%s at %s" % (_num(at[0]), every) if len(set(at)) == 1 else "%s at %s" % (
            ", ".join(_num(v) for v in at) if len(at) <= 6 else "%s to %s" % (_num(at[0]), _num(at[-1])), steps)
        levels = sorted(set(row["c"]))
        if len(levels) == 2:
            rare = min(levels, key=row["c"].count)
            idx = [str(j) for j, v in enumerate(row["c"]) if v == rare]
            lines.append("%s takes only the values %g and %g. It is %s; it is %g only at %s %s." % (
                _ch(row["name"], True), levels[0], levels[1], at_text, rare, "index" if len(idx) == 1 else "indices",
                _list(idx, 12)))
        else:
            lines.append("%s is %s; at the other time steps it ranges from %s to %s, median %s." % (
                _ch(row["name"], True), at_text, "%g" % row["lo"], "%g" % row["hi"], "%g" % row["med"]))
    const = [row for row in rows if row["const"]]
    if const:
        if len(const) <= 3:
            for row in const:
                lines.append("%s is %s at every index of the window." % (_ch(row["name"], True), _num(row["raw"][0])))
        else:
            lines.append("%d channels (%s) each hold one value over the whole window." % (
                len(const), _list(row["name"] for row in const)))
    lines.append("So no channel takes a value at %s outside the range it has at the other time steps." % steps)

    if src.get("Source") in TELEMETRY_FIRST:
        pick = rows[0]
        lines.append("In this source %s is the telemetry reading and the other channels are 0/1 command "
                     "flags, so the anomaly is in %s." % (_ch(pick["name"]), _ch(pick["name"])))
        if pick["const"]:
            lines.append("%s is %s at every index of the window, these time steps included."
                         % (_ch(pick["name"], True), _num(pick["raw"][0])))
    else:
        pick = max(rows, key=lambda row: row["dev"])
        if pick["dev"] > 0:
            lines.append("%s is the farthest from its median at these time steps, so the anomaly is put on "
                         "it." % _ch(pick["name"], True))
        else:
            lines.append("Every channel is at its median at these time steps; the anomaly is put on the first "
                         "channel, %s." % _ch(pick["name"]))
    at = {pick["raw"][j] for j in mask}
    if len(mask) <= 3:
        pattern = "Contextual Point Anomaly"
        lines.append("%s within its normal range, which makes this a Contextual Point Anomaly (1-3 points that are "
                     "not out of range by themselves)." % ("Its value at %s is" % steps if len(mask) == 1 else
                                                          "Its values at %s are" % steps))
    elif len(at) == 1:
        pattern = "Flatline Anomaly"
        lines.append("It holds %s at %s, which makes this a Flatline Anomaly (a reading that stays at one value)."
                     % (_num(next(iter(at))), every))
    else:
        return None
    return _done("Single-Channel Anomaly", [pick["name"]], [pattern], lines)


def _done(action, channels, patterns, lines, uni=False):
    if uni:
        answer, by, form = "Action: %s." % action, "by index", "two lines described above, with this Action"
    else:
        answer = "Action: %s; Channels: %s; Pattern: %s." % (action, ", ".join(channels), ", ".join(patterns))
        by, form = "by channel name and index", "four lines described above, with this Action, Channels and Pattern"
    text = ("\nFacts about this window, computed from the Observation:\n" + "\n".join("- " + l for l in lines) +
            "\n\nThe answer is therefore " + answer + "\n"
            "Write the Thought as your own analysis of the Observation that reaches this answer. Give the values at "
            "the anomalous time steps %s. If they do not differ from the rest of the window, say so plainly; do not "
            "describe a change that the values do not show. State the facts directly, without hedging words such as "
            "tentative, uncertain, unclear, ambiguous, best guess or weak evidence, and do not mention that these "
            "facts or this answer were provided. Answer in exactly the %s.\n" % (by, form))
    return dict(action=action, channels=list(channels), pattern=list(patterns), text=text)


def _runs(idx):
    """[5, 6, 7, 29, 30] -> [(5, 7), (29, 30)]"""
    out = []
    for j in idx:
        if out and j == out[-1][1] + 1:
            out[-1][1] = j
        else:
            out.append([j, j])
    return [tuple(r) for r in out]


def typical_step(c, ms):
    steps = [abs(c[j + 1] - c[j]) for j in range(len(c) - 1) if j not in ms and j + 1 not in ms]
    m = statistics.median(steps) if steps else 0.0
    if m > 0:
        return m
    nz = [s for s in steps if s > 0]
    return min(nz) if nz else 0.0


def steady(c, run, ms):
    a, b = run
    before = [j for j in range(a - 1, -1, -1) if j not in ms][:4][::-1]
    seq = before + list(range(a, b + 1)) if len(before) >= 2 else \
        list(range(a, b + 1)) + [j for j in range(b + 1, len(c)) if j not in ms][:4]
    d = [c[seq[i + 1]] - c[seq[i]] for i in range(len(seq) - 1)]
    if len(d) < 3 or not (all(x > 0 for x in d) or all(x < 0 for x in d)):
        return False
    return max(abs(x) for x in d) <= 4 * statistics.median(abs(x) for x in d)


def smooth(c, run, ms):
    a, b = run
    seq = ([j for j in range(a - 1, -1, -1) if j not in ms][:4][::-1] + list(range(a, b + 1)) +
           [j for j in range(b + 1, len(c)) if j not in ms][:4])
    d = [(c[seq[i + 1]] - c[seq[i]]) / (seq[i + 1] - seq[i]) for i in range(len(seq) - 1)]
    typ = typical_step(c, ms)
    return len(d) >= 3 and typ > 0 and max(abs(d[i + 1] - d[i]) for i in range(len(d) - 1)) <= typ


def on_course(c, run, ms):
    return steady(c, run, ms) or smooth(c, run, ms)


def _at(raw, idx):
    """'3, 5 and 7 at indices 4-6' / '3 at index 4'"""
    vals = [_num(raw[j]) for j in idx]
    where = "index %d" % idx[0] if len(idx) == 1 else "indices %d-%d" % (idx[0], idx[-1])
    return "%s at %s" % (_list(vals, 12), where)


def _slope(c, idx):
    return statistics.linear_regression(idx, [c[j] for j in idx]).slope if len(idx) >= 2 else 0.0


def _where(idx):
    """[21, 22, 23, 31] -> 'indices 21-23, 31'; [5] -> 'index 5'"""
    if len(idx) == 1:
        return "index %d" % idx[0]
    return "indices " + ", ".join("%d" % a if a == b else "%d-%d" % (a, b) for a, b in _runs(sorted(idx)))


def channel_lines(name, mid, c, raw, ms, pattern=(), rates=True):
    """What one channel (or the univariate series) does at the anomalous time steps, in numbers."""
    n = len(c)
    out = [j for j in range(n) if j not in ms]
    vals_out = [c[j] for j in out]
    lo, hi, med = min(vals_out), max(vals_out), statistics.median(vals_out)
    typ = typical_step(c, ms)
    lines = []
    for a, b in _runs(sorted(ms)):
        idx = list(range(a, b + 1))
        if len(idx) <= 6:
            text = "%s is %s" % (name, _at(raw, idx))
        else:
            ins = [c[j] for j in idx]
            text = "Over indices %d-%d %s goes from %s to %s, between %g and %g, mean %.4g" % (
                a, b, mid, _num(raw[a]), _num(raw[b]), min(ins), max(ins), statistics.mean(ins))
        before = [j for j in (a - 2, a - 1) if j >= 0 and j not in ms]
        after = [j for j in (b + 1, b + 2) if j < n and j not in ms]
        near = []
        if before:
            near.append("%s just before" % _at(raw, before))
        if after:
            near.append("%s just after" % _at(raw, after))
        lines.append(text + ("; it is " + " and ".join(near) if near else "") + ".")
    above = [j for j in sorted(ms) if c[j] > hi]
    below = [j for j in sorted(ms) if c[j] < lo]
    far = [j for j in above if c[j] - hi >= typ] + [j for j in below if lo - c[j] >= typ]
    rel = ("its values at the anomalous time steps are within this range" if not above and not below else
           "at %s it is outside this range" % _where(far) if far else
           "at %s it is just past the end of this range, by less than one of its usual steps" % _where(above + below))
    lines.append("At the other time steps %s ranges from %g to %g, median %g; %s." % (mid, lo, hi, med, rel))
    pattern = set(pattern)
    long_runs = [r for r in _runs(sorted(ms)) if r[1] - r[0] >= 3]
    if rates and long_runs and pattern & {"Drift Anomaly", "Trend Change Anomaly"}:
        a, b = long_runs[0]
        prev = [j for j in range(max(0, a - 10), a) if j not in ms]
        nxt = [j for j in range(b + 1, min(n, b + 11)) if j not in ms]
        rate = "It changes by about %+.3g per step over indices %d-%d" % (_slope(c, list(range(a, b + 1))), a, b)
        if len(prev) >= 3:
            rate += ", and by about %+.3g per step over indices %d-%d before them" % (_slope(c, prev), prev[0], prev[-1])
        elif len(nxt) >= 3:
            rate += ", and by about %+.3g per step over indices %d-%d after them" % (_slope(c, nxt), nxt[0], nxt[-1])
        lines.append(rate + ".")
    if long_runs and pattern & {"Noise Burst Anomaly", "Variance Drop Anomaly", "Flatline Anomaly"}:
        ins = [c[j] for a, b in long_runs for j in range(a, b + 1)]
        lines.append("Its standard deviation is %.3g at the anomalous time steps and %.3g at the other time steps."
                     % (statistics.pstdev(ins), statistics.pstdev(vals_out)))
    return lines


def describe(src, action, channels=(), pattern=(), notes=(), rates=True):
    """Facts for a record whose answer was decided from its values (fix_with_llm.py --answers)."""
    obs, uni = src["Observation"], not isinstance(src["Observation"], str)
    if uni:
        names, raw = ["The series"], [[repr(v) for v in obs]]
    else:
        names, raw = channel_names(obs), _raw_values(obs)
    vals = [[float(v) for v in r] for r in raw]
    n = min(len(c) for c in vals)
    ms = {j for j, m in enumerate(src.get("MaskLabel") or []) if m and j < n}
    where = anomaly_indices(src["MaskLabel"])
    lines = ["The anomalous time step is index %s." % where if len(ms) == 1 else "The anomalous time steps are indices %s." % where]
    if 0 in ms:
        lines.append("The window starts at index 0, so the time steps before it are not visible.")
    if n - 1 in ms:
        lines.append("The window ends at index %d, so the time steps after it are not visible." % (n - 1))
    warnings = []
    if uni:
        lines += channel_lines("The series", "the series", vals[0], raw[0], ms, [action], rates)
    else:
        chosen = [names.index(ch) for ch in channels]
        for i in chosen:
            lines += channel_lines(_ch(names[i], True), _ch(names[i]), vals[i], raw[i], ms, pattern, rates)
        within, moving = [], []
        for i, (nm, c) in enumerate(zip(names, vals)):
            if i in chosen:
                continue
            out = [c[j] for j in range(n) if j not in ms]
            lo, hi, typ = min(out), max(out), typical_step(c, ms)
            far = [j for j in ms if c[j] - hi >= typ > 0 or lo - c[j] >= typ > 0 or (typ == 0 and not lo <= c[j] <= hi)]
            if not far:
                within.append(nm)
            elif all(on_course(c, r, ms) for r in _runs(sorted(far))):
                moving.append(nm)
            else:
                warnings.append(nm)
        named = [_ch(nm) for nm in within]
        if within and not moving and not warnings:
            lines.append("Every other channel (%s) stays within the range it has at the other time steps, or passes "
                         "its end by less than one of its usual steps." % _list(named))
        elif len(within) == 1:
            lines.append("%s stays within the range it has at the other time steps, or passes its end by less than "
                         "one of its usual steps." % _ch(within[0], True))
        elif within:
            lines.append("%s stay within the range they have at the other time steps, or pass its end by less than "
                         "one of their usual steps." % _list(named))
        if moving:
            one = len(moving) == 1
            lines.append("%s %s past %s earlier values at these time steps only because %s the smooth rise or fall "
                         "of the time steps next to %s, with no jump." % (
                             _list([_ch(nm) for nm in moving]), "is" if one else "are", "its" if one else "their",
                             "it continues" if one else "they continue", "it" if one else "them"))
    lines += list(notes)
    out = _done(action, channels, pattern, lines, uni=uni)
    out["warnings"] = warnings
    return out
