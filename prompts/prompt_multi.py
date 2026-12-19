"""Multivariate prompts: the categories and patterns, the labeling prompt and the evaluation prompts."""
import re

from prompts.prompt_uni import ANOMALY_DICT as _UNI_DICT, anomaly_indices

BASE_SYSTEM_PROMPT = "You are a helpful assistant."

ANOMALY_DICT = {
  "Normal Sequence": (0, "All channels behave normally and their relationships stay stable."),
  "Single-Channel Anomaly": (1, "Exactly one channel shows an anomaly while all other channels behave normally."),
  "Multi-Channel Anomaly": (2, "Two or more channels, but not all of them, show an anomaly at about the same time."),
  "System-wide Anomaly": (3, "All channels show an anomaly at the same time."),
  "Propagated Anomaly": (4, "An anomaly appears first in one channel and then, after a visible delay, in other channels."),
  "Correlation Break Anomaly": (5, "Channels that normally move together (or in opposite directions) stop doing so or reverse their relationship, while each channel stays within its normal range."),
  "Trend Divergence Anomaly": (6, "Channels that normally share a trend gradually separate, without an abrupt anomaly in any single channel."),
  "Lag Change Anomaly": (7, "The usual time delay between related channels changes: responses come earlier, later, or out of sync."),
}

CHANNEL_CATEGORIES = {"Single-Channel Anomaly", "Multi-Channel Anomaly", "System-wide Anomaly",
                      "Propagated Anomaly", "Correlation Break Anomaly", "Trend Divergence Anomaly",
                      "Lag Change Anomaly"}
PATTERN_CATEGORIES = {"Single-Channel Anomaly", "Multi-Channel Anomaly", "System-wide Anomaly",
                      "Propagated Anomaly"}

PATTERN_DICT = {k: v for k, v in _UNI_DICT.items() if v[0] >= 1}

NORMAL_THOUGHT = ("This sequence is normal: every channel follows its ordinary behaviour, the relationships "
                  "between channels stay unchanged, and no anomaly pattern is present.")


def indexed_observation(observation):
    def number(m):
        return "%s%s]" % (m.group(1), ", ".join("%d: %s" % (i, v.strip()) for i, v in enumerate(m.group(2).split(","))))
    return re.sub(r'("[^"]+"\s*:\s*\[)([^\]]*)\]', number, observation)


def channel_note(observation):
    if len(re.findall(r'"[^"]+"\s*:\s*\[', observation)) != 2:
        return ""
    return ("This window has only two channels. If both of them are involved, the Action is System-wide Anomaly, "
            "not Multi-Channel Anomaly.")


_RULES = """Rules for choosing the category:
- Choose 1-4 when at least one channel shows a clear anomaly pattern of its own (spike, level shift, flatline, ...).
- Choose 5-7 only when no channel shows such a pattern by itself and the anomaly is in how the channels relate to each other.
- Single-Channel, Multi-Channel or System-wide: count the channels that actually show the anomaly. Choose System-wide only if every channel shows it; if some channels behave normally, choose Multi-Channel and list only the involved channels. With only two channels, both showing the anomaly is System-wide, never Multi-Channel.
- Channels: for categories 1-7, list the involved channel names exactly as written in the Observation, separated by commas (for 4, in the order the anomaly appears); for 3 you may write all. For 0, write None.
- Pattern: a drop to zero, -1 or another missing-data placeholder is Dropout Anomaly however long it lasts, not Flatline Anomaly.
- Pattern: for categories 1-4 it is required: give the anomaly pattern seen in those channels, chosen from the pattern list. If the involved channels show different patterns, list each of them, separated by commas, with the most prominent first. For 0 and 5-7, write None."""

EXAMPLES = [
  ('"A": [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4]; "B": [2.1, 2.3, 2.5, 2.7, 2.9, 3.1, 3.3, 3.5]; "C": [0.5, 0.5, 0.6, 0.6, 0.7, 0.7, 0.8, 0.8]',
   "All three channels rise smoothly and together. No channel has a jump, spike or flat segment, and their relationship stays the same.",
   "Normal Sequence", "None", "None"),
  ('"A": [1.0, 1.1, 1.0, 6.0, 1.0, 1.1, 1.0, 1.1]; "B": [2.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0, 2.1]; "C": [0.5, 0.6, 0.5, 0.6, 0.5, 0.6, 0.5, 0.6]',
   "Only A jumps to 6.0 at index 3 and immediately returns; B and C keep their normal small oscillation.",
   "Single-Channel Anomaly", "A", "Spike Anomaly"),
  ('"A": [1.0, 1.1, 1.0, 1.1, 3.0, 3.1, 3.0, 3.1]; "B": [2.0, 2.1, 2.0, 2.1, 4.0, 4.1, 4.0, 4.1]; "C": [0.5, 0.6, 0.5, 0.6, 0.5, 0.6, 0.5, 0.6]',
   "A and B both step up by about 2.0 at index 4 and stay at the new level, while C keeps its normal behaviour.",
   "Multi-Channel Anomaly", "A, B", "Level Shift Anomaly"),
  ('"A": [1.0, 1.1, 1.0, 1.1, 0.0, 0.0, 0.0, 1.1]; "B": [2.0, 2.1, 2.0, 2.1, 0.0, 0.0, 0.0, 2.1]; "C": [0.5, 0.6, 0.5, 0.6, 0.0, 0.0, 0.0, 0.6]',
   "All three channels fall to exactly 0.0 at index 4 for three points and then recover together, a system-wide signal loss.",
   "System-wide Anomaly", "A, B, C", "Dropout Anomaly"),
  ('"A": [1.0, 1.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]; "B": [2.0, 2.0, 2.0, 2.0, 6.0, 2.0, 2.0, 2.0, 2.0]; "C": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 4.5, 0.5, 0.5]',
   "A spike appears in A at index 2, then in B at index 4, then in C at index 6: the same anomaly travels from channel to channel with a delay.",
   "Propagated Anomaly", "A, B, C", "Spike Anomaly"),
  ('"A": [1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0]; "B": [1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 3.0, 2.0, 1.0, 2.0]',
   "A and B move up and down together for two cycles. From index 8 B moves opposite to A, although both stay within their usual range of 1.0 to 3.0.",
   "Correlation Break Anomaly", "A, B", "None"),
  ('"A": [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8]; "B": [1.0, 1.2, 1.4, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2]',
   "A and B rise together at first. From index 4 B keeps rising smoothly but more slowly, so the gap to A widens gradually; neither channel has an abrupt change.",
   "Trend Divergence Anomaly", "A, B", "None"),
  ('"A": [0.0, 5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0]; "B": [0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0]',
   "B normally responds one step after each pulse of A (indices 2 and 6), but after A's pulse at index 9 the response of B comes three steps later, at index 12.",
   "Lag Change Anomaly", "A, B", "None"),
]


def _build(labeled):
    """labeled=False: evaluation prompt (no label given)."""
    names = list(ANOMALY_DICT)
    n = len(names) - 1
    lines = []
    lines.append("You are an expert in multivariate time series anomaly detection. We provide a multivariate time series "
                 "(called Observation), where each channel is given by its name and values. Your task is to identify the "
                 "anomaly type (called Action), the channels involved (called Channels) and the anomaly pattern in those "
                 "channels (called Pattern), and provide your reasoning (called Thought).")
    lines.append("")
    lines.append("The Action must be one of the following %d types, where type 0 means no anomaly. The definitions are:" % (n + 1))
    lines.append("")
    for name in names:
        lines.append("%d. %s: %s" % (ANOMALY_DICT[name][0], name, ANOMALY_DICT[name][1]))
    lines.append("")
    lines.append("The Pattern must be one of the following univariate anomaly patterns:")
    lines.append("")
    for name in PATTERN_DICT:
        lines.append("- %s: %s" % (name, PATTERN_DICT[name][1]))
    lines.append("")
    lines.append(_RULES)
    lines.append("")
    lines.append("Here are some examples. Each point of a channel is written as index: value.")
    lines.append("")
    for obs, thought, action, channels, pattern in EXAMPLES:
        lines.append("Observation: " + indexed_observation(obs))
        lines.append("Thought: " + thought)
        lines.append("Action: " + action)
        lines.append("Channels: " + channels)
        lines.append("Pattern: " + pattern)
        lines.append("")
    if labeled:
        lines.append("Here is a multivariate time series observation from the domain of {our_source}. It is known to be "
                     "anomalous, and the anomalous time steps are at indices {our_anomaly_indices} (counting from 0).")
    else:
        lines.append("Here is a multivariate time series observation from the domain of {our_source}.")
    lines.append("Observation: {our_observation}")
    lines.append("")
    if labeled:
        lines.append("Find which channels behave differently at time steps {our_anomaly_indices} compared with the rest "
                     "of the window, even if the difference is subtle. Choose the Action from types 1-7 by which "
                     "channels are involved and how they relate, and put the shape of the change in Pattern; the Action "
                     "must not be Normal Sequence or a pattern name. In the Thought, refer to the channels and time "
                     "steps by name and index and describe how their values differ, as your own analysis: do not refer to "
                     "these rules or instructions, and do not use words such as labelled, label, known or given.")
        lines.append("{our_channel_note}")
        channels_line = "Channels: <channel names>"
        pattern_line = "Pattern: <pattern name(s), most prominent first, required for categories 1-4; None for categories 5-7>"
    else:
        lines.append("Write the Thought as an analysis of this observation: say which channels change, where and how.")
        channels_line = "Channels: <channel names; None only for category 0>"
        pattern_line = "Pattern: <pattern name(s), most prominent first, required for categories 1-4; None only for categories 0 and 5-7>"
    lines.append("Answer in exactly these four lines and nothing else, where the Action is a category name, not a number:")
    lines.append("Thought: \\boxed1{{<your reasoning>}}")
    lines.append("Action: \\boxed2{{<category name>}}")
    lines.append(channels_line)
    lines.append(pattern_line)
    return "\n".join(lines) + "\n"


USER_DETECTION_LABELED_PROMPT = _build(labeled=True)
USER_DETECTION_INDEXED_PROMPT = _build(labeled=False)

USER_LOCATION_PROMPT = "\n".join([
    "You are an expert in multivariate time series anomaly detection. We provide a multivariate time series (called "
    "Observation), where each channel is given by its name and values. Find the time steps at which the series is "
    "anomalous (called Location).",
    "",
    "Here is a multivariate time series observation from the domain of {our_source}. Each point of a channel is "
    "written as index: value, and all channels share the same time steps.",
    "Observation: {our_observation}",
    "",
    "Give the indices of all anomalous time steps, counting from 0, whichever channels show the anomaly: a run of "
    "consecutive time steps as a range such as 12-15 and a single time step as one index such as 40, separated by "
    "commas. Write None if the observation has no anomaly.",
    "Answer in exactly this line and nothing else:",
    "Location: \\boxed3{{<indices or None>}}"]) + "\n"

_first = min(i for i in (USER_DETECTION_LABELED_PROMPT.find(k)
                         for k in ("{our_label}", "{our_source}", "{our_observation}", "{our_anomaly_indices}"))
             if i >= 0)
CACHE_PREFIX = USER_DETECTION_LABELED_PROMPT[:_first].replace("{{", "{").replace("}}", "}")
