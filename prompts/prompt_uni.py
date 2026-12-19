"""Univariate prompts: the anomaly categories, the labeling prompt and the evaluation prompts."""
import json

BASE_SYSTEM_PROMPT = "You are a helpful assistant."

ANOMALY_DICT = {
  "Normal Sequence": (0, "There are no abnormal situations in this time series."),
  "Spike Anomaly": (1, "1-3 consecutive points jump far above or below the rest of the window and then immediately return."),
  "Contextual Point Anomaly": (2, "1-3 points stay within the normal value range of the window but break the local pattern, e.g. a value at the wrong phase of a periodic signal or a jump against an otherwise smooth curve."),
  "Spike Cluster Anomaly": (3, "Two or more separate spikes or very short bursts appear in the window."),
  "Transient Shock Anomaly": (4, "The series jumps abruptly and then decays gradually back toward its previous level (fast change, slow recovery)."),
  "Level Shift Anomaly": (5, "The level steps abruptly to a new value and stays there until the end of the window."),
  "Temporary Level Shift Anomaly": (6, "The level steps abruptly to a new value, stays there for at least 4 points, and then steps back."),
  "Trend Change Anomaly": (7, "An existing trend abruptly changes its slope or reverses its direction, without a jump in level."),
  "Drift Anomaly": (8, "A previously stable level gradually moves away from its baseline, without any abrupt step, and does not come back within the window."),
  "Bump/Dip Anomaly": (9, "The level gradually rises (bump) or falls (dip) over several points and then gradually returns toward its previous level, forming a smooth hump or trough without abrupt steps."),
  "Noise Burst Anomaly": (10, "The random fluctuation becomes much larger over a segment while the average level stays about the same."),
  "Variance Drop Anomaly": (11, "The fluctuation becomes much smaller over a segment, but the values are not constant."),
  "Amplitude Change Anomaly": (12, "Repeating cycles keep their shape and period but become clearly larger or smaller."),
  "Frequency Change Anomaly": (13, "Repeating cycles become clearly faster or slower (shorter or longer period)."),
  "Phase/Timing Anomaly": (14, "A cycle starts too early or too late, or a cycle is missing or an extra one appears, while the cycle shape is unchanged."),
  "Waveform Shape Anomaly": (15, "One or more cycles (or a subsequence) have a clearly different shape from the normal cycles, even if the values stay in the normal range."),
  "Flatline Anomaly": (16, "The value stays exactly or almost constant at an otherwise normal level for several points where the signal should fluctuate (stuck sensor or repeated values)."),
  "Dropout Anomaly": (17, "The values suddenly fall to zero, to the minimum possible value, or to a placeholder for missing data such as -1 (signal loss), for one point or a long run."),
}

NORMAL_THOUGHT = ("This sequence is normal: the values follow the ordinary behaviour of this series, "
                  "and no anomaly pattern is present.")


def anomaly_indices(mask_label):
    """MaskLabel [0, 0, 1, 1, 1, 0, 1] -> "2-4, 6" (0-based), used in the labeling prompt."""
    runs, start = [], None
    for i, v in enumerate(list(mask_label) + [0]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append("%d" % start if i - 1 == start else "%d-%d" % (start, i - 1))
            start = None
    return ", ".join(runs) or "none"


def indexed_observation(values):
    """[3.0, 5.0] -> "0: 3.0, 1: 5.0": how the labeling prompt shows a univariate Observation."""
    return ", ".join("%d: %r" % (i, v) for i, v in enumerate(values))


_RULES = """Rules for choosing the category:
- Choose the single category that best describes the main anomaly in the window.
- Spike vs Dropout: a short jump to exactly zero, the minimum possible value or a missing-data placeholder such as -1 is a Dropout Anomaly; other short jumps are Spike Anomaly.
- Flatline vs Dropout: a run of zero, -1 or another missing-data placeholder is a Dropout Anomaly however long it lasts; Flatline is a value stuck at an otherwise normal level.
- Level Shift vs Temporary Level Shift: if the level returns before the end of the window, it is a Temporary Level Shift Anomaly.
- Trend Change vs Drift: Trend Change needs an existing trend whose slope changes; Drift starts from a stable level.
- Drift vs Bump/Dip: if the level gradually comes back before the end of the window, it is a Bump/Dip Anomaly.
- Bump/Dip vs Transient Shock and Temporary Level Shift: those start with an abrupt jump or step; a Bump/Dip rises and falls gradually.
- If several patterns appear, choose the one that describes the main anomaly.
- Amplitude Change, Frequency Change, Phase/Timing and Waveform Shape (12-15) require at least two normal cycles to be visible in the window."""

EXAMPLES = [
  ("[0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0]",
   "The series repeats the same cycle [0, 1, 0, -1] with a constant amplitude and period. There are no jumps, level changes or irregular cycles.",
   "Normal Sequence"),
  ("[1.2, 1.3, 1.1, 1.2, 1.3, 1.1, 1.2, 6.5, 1.2, 1.3, 1.1, 1.2, 1.3, 1.1, 1.2, 1.3]",
   "The values stay around 1.2, except index 7 which jumps to 6.5 and immediately returns to the normal range.",
   "Spike Anomaly"),
  ("[0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, -1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0]",
   "The cycle [0, 1, 0, -1] repeats, but index 9 is -1 where the cycle expects 1. The value is inside the normal range, it is only wrong for its position in the cycle.",
   "Contextual Point Anomaly"),
  ("[1.0, 1.1, 5.2, 1.0, 1.1, 1.0, 4.8, 1.1, 1.0, 1.1, 1.0, 5.5, 1.0, 1.1, 1.0, 1.1]",
   "The baseline is about 1.0, and three separate spikes appear at indices 2, 6 and 11, each returning to the baseline immediately.",
   "Spike Cluster Anomaly"),
  ("[2.0, 2.1, 2.0, 2.1, 2.0, 8.0, 6.2, 4.9, 4.0, 3.3, 2.9, 2.6, 2.4, 2.2, 2.1, 2.0]",
   "At index 5 the value jumps from 2.0 to 8.0 and then decays step by step back to 2.0, a fast change followed by a slow recovery.",
   "Transient Shock Anomaly"),
  ("[1.0, 1.1, 0.9, 1.0, 1.1, 0.9, 1.0, 1.1, 4.0, 4.1, 3.9, 4.0, 4.1, 3.9, 4.0, 4.1]",
   "The level steps from about 1.0 to about 4.0 at index 8 and stays at the new level until the end of the window.",
   "Level Shift Anomaly"),
  ("[1.0, 1.1, 0.9, 1.0, 1.1, 4.0, 4.1, 3.9, 4.0, 4.1, 3.9, 1.0, 1.1, 0.9, 1.0, 1.1]",
   "The level steps from about 1.0 to about 4.0 at index 5, stays there for six points, and steps back to 1.0 at index 11.",
   "Temporary Level Shift Anomaly"),
  ("[1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.6, 1.5, 1.4, 1.3, 1.2, 1.1, 1.0, 0.9]",
   "The series rises steadily by 0.1 per step, then at index 8 the trend reverses and it falls by 0.1 per step, without any jump in level.",
   "Trend Change Anomaly"),
  ("[5.0, 5.1, 4.9, 5.0, 5.1, 5.0, 5.2, 5.3, 5.5, 5.6, 5.8, 6.0, 6.1, 6.3, 6.5, 6.6]",
   "The series is stable around 5.0 at first, then from index 6 it slowly and steadily moves away from that baseline with no abrupt step.",
   "Drift Anomaly"),
  ("[1.0, 1.1, 1.0, 1.1, 1.4, 1.9, 2.5, 2.9, 3.0, 2.7, 2.2, 1.7, 1.3, 1.1, 1.0, 1.1]",
   "The series is stable around 1.0, rises gradually from index 4 to a peak of 3.0 at index 8, and then falls gradually back to about 1.0 by index 13, a smooth hump without any abrupt step.",
   "Bump/Dip Anomaly"),
  ("[3.0, 3.1, 2.9, 3.0, 3.1, 2.9, 4.2, 1.8, 4.5, 1.6, 4.1, 2.0, 3.0, 3.1, 2.9, 3.0]",
   "The values fluctuate slightly around 3.0, but between indices 6 and 11 the fluctuation becomes much larger while the average stays near 3.0.",
   "Noise Burst Anomaly"),
  ("[2.0, 3.1, 1.2, 2.8, 1.5, 3.0, 1.1, 2.9, 2.1, 2.2, 2.0, 2.1, 2.2, 2.1, 2.0, 2.1]",
   "The first half fluctuates strongly between about 1.1 and 3.1, while from index 8 the values only vary between 2.0 and 2.2. The fluctuation shrinks but does not become constant.",
   "Variance Drop Anomaly"),
  ("[0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 3.0, 0.0, -3.0, 0.0, 3.0, 0.0, -3.0]",
   "Two normal cycles [0, 1, 0, -1] are followed by cycles with the same shape and period but three times the amplitude.",
   "Amplitude Change Anomaly"),
  ("[0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]",
   "The first two cycles have a period of 4 points, but from index 8 the series alternates every point, so the period drops to 2.",
   "Frequency Change Anomaly"),
  ("[0.0, 2.0, 4.0, 2.0, 0.0, 2.0, 4.0, 2.0, 0.0, 0.0, 0.0, 2.0, 4.0, 2.0, 0.0, 2.0, 4.0, 2.0]",
   "The cycle [0, 2, 4, 2] repeats regularly, but after index 8 the next cycle starts two points late. The cycle shape itself is unchanged.",
   "Phase/Timing Anomaly"),
  ("[0.0, 2.0, 4.0, 2.0, 0.0, 2.0, 4.0, 2.0, 0.0, 1.0, 1.0, 4.0, 0.0, 2.0, 4.0, 2.0]",
   "The cycle [0, 2, 4, 2] repeats, but the third cycle [0, 1, 1, 4] has a different shape: a slow start and a late sharp peak, although all values stay within 0 to 4.",
   "Waveform Shape Anomaly"),
  ("[1.0, 1.4, 0.8, 1.2, 1.5, 0.9, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3, 1.1, 0.9]",
   "The series fluctuates normally, then from index 6 to 13 it repeats exactly 1.3 for eight points before fluctuating again, like a stuck sensor.",
   "Flatline Anomaly"),
  ("[5.2, 5.0, 5.3, 5.1, 4.9, 5.2, 0.0, 0.0, 0.0, 0.0, 0.0, 5.1, 5.0, 5.3, 5.2, 4.9]",
   "The values stay around 5.1, then from index 6 to 10 they fall to exactly 0.0 before returning, which indicates signal loss.",
   "Dropout Anomaly"),
]


def _build(labeled):
    """labeled=False: evaluation prompt (no label given)."""
    names = list(ANOMALY_DICT)
    n = len(names) - 1
    lines = []
    lines.append("You are an expert in time series anomaly detection. Given a time series (called Observation), "
                 "give its anomaly type (called Action) and your reasoning (called Thought).")
    lines.append("The Action is one of the following types 0-%d, where 0 means no anomaly:" % n)
    lines.append("")
    for name in names:
        lines.append("%d. %s: %s" % (ANOMALY_DICT[name][0], name, ANOMALY_DICT[name][1]))
    lines.append("")
    lines.append(_RULES)
    lines.append("")
    lines.append("Here are some examples. Each point of an observation is written as index: value.")
    lines.append("")
    for obs, thought, action in EXAMPLES:
        lines.append("Observation: " + indexed_observation(json.loads(obs)))
        lines.append("Thought: " + thought)
        lines.append("Action: " + action)
        lines.append("")
    if labeled:
        lines.append("Here is a time series observation from the domain of {our_source}. It is known to be anomalous, "
                     "and the anomalous points are at indices {our_anomaly_indices} (counting from 0).")
    else:
        lines.append("Here is a time series observation from the domain of {our_source}.")
    lines.append("Observation: {our_observation}")
    lines.append("")
    if labeled:
        lines.append("Choose the category that best describes how the points at indices {our_anomaly_indices} differ "
                     "from the rest of the window, even if the difference is subtle; the Action must not be Normal "
                     "Sequence. In the Thought, refer to these points by their indices and describe how their "
                     "values differ, as your own analysis: do not refer to these rules or instructions, and do not use "
                     "words such as labelled, label, known or given.")
    else:
        lines.append("Write the Thought as an analysis of this observation: say where and how the values change.")
    lines.append("Answer in exactly these two lines and nothing else, where the Action is a category name, not a number:")
    lines.append("Thought: \\boxed1{{<your reasoning>}}")
    lines.append("Action: \\boxed2{{<category name>}}")
    return "\n".join(lines) + "\n"


USER_DETECTION_LABELED_PROMPT = _build(labeled=True)
USER_DETECTION_INDEXED_PROMPT = _build(labeled=False)

USER_LOCATION_PROMPT = "\n".join([
    "You are an expert in time series anomaly detection. Given a time series (called Observation), find the points "
    "that are anomalous (called Location).",
    "",
    "Here is a time series observation from the domain of {our_source}. Each point is written as index: value.",
    "Observation: {our_observation}",
    "",
    "Give the indices of all anomalous points, counting from 0: a run of consecutive points as a range such as 12-15 "
    "and a single point as one index such as 40, separated by commas. Write None if the observation has no anomaly.",
    "Answer in exactly this line and nothing else:",
    "Location: \\boxed3{{<indices or None>}}"]) + "\n"

_first = min(i for i in (USER_DETECTION_LABELED_PROMPT.find(k)
                         for k in ("{our_label}", "{our_source}", "{our_observation}", "{our_anomaly_indices}"))
             if i >= 0)
CACHE_PREFIX = USER_DETECTION_LABELED_PROMPT[:_first].replace("{{", "{").replace("}}", "}")
