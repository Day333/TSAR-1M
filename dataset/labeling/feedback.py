"""Correction messages sent back to the model when an answer fails a check."""
import re

LABEL_LEAK = re.compile(
    r"\blabel(?:l?ed|s)?\b|\bunlabel|\bknown (?:to be )?(?:anomal|abnormal)|\bknown anomal"
    r"|\bgiven (?:indices|positions|time steps|range|segment|window)"
    r"|\b(?:indices|positions|time steps) (?:that )?(?:were |are )?given\b"
    r"|\bwe (?:were|are) told\b|\bas instructed\b|\bmarked as anomal"
    r"|\b(?:the|these|those|this|that) (?:rules?(?! out\b)|instructions?|guidelines?|prompt)\b", re.I)

SELF_CORRECTION = re.compile(r"\bmore precisely\b|(?<!which )(?<!this )(?<!that )(?<!it )\bis not the case\b", re.I)

HEDGE = re.compile(r"\btentative|\buncertain|\bbest guess|\bguess(?:es|ing)?\b|\bweak (?:evidence|signal|support)"
                   r"|\bevidence is (?:weak|thin|limited)|\bcannot be (?:sure|certain)|\bhard to (?:tell|say)"
                   r"|\bunclear\b|\bspeculative|\bambiguous", re.I)

_TAIL = (" Answer again in exactly the same format. The Thought must analyse the observation, agree with the "
         "Action, and must not mention this correction.")


def label_conflict(action, label):
    if label == "Normal":
        msg = ('Your Action "%s" contradicts the known label: this sequence is Normal, so the Action must be '
               "Normal Sequence. In the Thought, explain why the changes you noticed are ordinary behaviour "
               "for this domain." % action)
    else:
        msg = ('Your Action "%s" contradicts the known label: this sequence is an Anomaly, so the Action must '
               "not be Normal Sequence. Choose the category that best describes the known anomalous points, even if "
               "the difference is subtle." % action)
    return msg + _TAIL


def unknown_action(action, names, pattern_names=()):
    if not action:
        msg = "Your answer has no valid Action line."
    elif action.strip(" .").lower() == "none":
        msg = ("None is not allowed: this sequence is known to be anomalous. Choose the category that best "
               "describes the known anomalous points, even if the difference is subtle.")
    else:
        msg = '"%s" is not an allowed Action.' % action
        if action in pattern_names:
            msg += " It is a Pattern name, which belongs only in the Pattern line."
    msg += " The Action must be exactly one of: %s." % ", ".join(n for n in names if n != "Normal Sequence")
    return msg + _TAIL


def label_leak():
    return ("Your Thought refers to the given label, positions or rules (for example \"labelled\", \"known\", "
            "\"given\" or \"the rules\"). Rewrite it as your own analysis of the values, calling the points by "
            "their indices." + _TAIL)


def missing_thought():
    return "Your answer has no Thought line." + _TAIL


def self_correction():
    return ("Your Thought corrects itself along the way (for example \"... more precisely ...\"), which leaves the "
            "wrong statement in the text. Rewrite it so that it states only the correct values." + _TAIL)


def not_dropout(value):
    return ("Every anomalous point in this window is %s. In this series %s is a missing-data value, so the Action "
            "must be Dropout Anomaly, even if the point looks the same as its neighbours. Rewrite the Thought so that "
            "it explains this value as dropped data and agrees with this Action." % (value, value) + _TAIL)


def edge_point(at_end):
    where, hidden, verb = ("the end", "after", "ends") if at_end else ("the start", "before", "starts")
    return ("The anomalous point is the only one in this window and it sits at %s of the window, so whatever comes %s "
            "it is not visible. Rewrite your answer using only the values inside the window. In the Thought, say what "
            "the value at this point is and how it compares with its neighbours. Do not invent a jump or a trend break "
            "that the values do not show, do not guess about values outside the window, and do not present other parts "
            "of the window as the anomaly. If the point clearly stands out from its neighbours, choose the category "
            "that fits it. If it looks ordinary, say so plainly and say that the window %s there, and answer "
            "Contextual Point Anomaly, the category for a point whose value is not out of range by itself. The Action "
            "must not be Normal Sequence." % (where, hidden, verb) + _TAIL)


def system_wide_wording():
    return ("Every channel is involved, so the Action is System-wide Anomaly, but your Thought describes only some of "
            "the channels (for example \"multi-channel\" or \"two of the channels\"). Rewrite it so that it agrees "
            "with this Action." + _TAIL)


def expected_answer(action, channels, pattern, got):
    if not channels and not pattern:
        return ("Your answer (Action %s) is not the answer the values give. Use exactly: Action %s, and write the "
                "Thought from the facts about the anomalous time steps so that it reaches this answer."
                % (got[0] or "none", action) + _TAIL)
    return ("Your answer (Action %s; Channels %s; Pattern %s) is not the answer the values give. Use exactly: "
            "Action %s; Channels %s; Pattern %s, and write the Thought from the facts about the anomalous time steps "
            "so that it reaches this answer." % (
                got[0] or "none", ", ".join(got[1]) or "None", ", ".join(got[2]) or "None",
                action, ", ".join(channels), ", ".join(pattern)) + _TAIL)


def hedged():
    return ("Your Thought hedges (for example \"tentative\", \"uncertain\", \"best guess\" or \"weak evidence\"). "
            "State what the values show directly: if the values at the anomalous time steps do not differ from the "
            "rest of the window, say so plainly." + _TAIL)


def format_markers():
    return ("Your Thought contains format markers such as \\boxed or a second Thought line. Write the analysis "
            "once, as plain text inside the Thought box." + _TAIL)


def _channel_count(action, n_channels):
    if action == "Single-Channel Anomaly":
        return ("Single-Channel Anomaly means exactly one channel shows the anomaly. If more channels are "
                "involved, choose Multi-Channel Anomaly or System-wide Anomaly instead.")
    if action == "Multi-Channel Anomaly":
        return ("Multi-Channel Anomaly means at least two but not all %d channels show the anomaly. If only one "
                "channel is involved, choose Single-Channel Anomaly; if every channel is involved, choose "
                "System-wide Anomaly." % n_channels)
    if action == "System-wide Anomaly":
        return ("System-wide Anomaly means every one of the %d channels shows the anomaly (then you may write "
                "all). If only some channels are involved, choose Multi-Channel Anomaly and list just those "
                "channels; do not write all for channels that behave normally." % n_channels)
    return "%s needs at least two channels in Channels." % action


_FIELD_MESSAGES = {
    "unknown_channel": lambda action, n: (
        "Channels must use the channel names exactly as written in the Observation, separated by commas."),
    "missing_channels": lambda action, n: "For %s, Channels must list the channels involved." % action,
    "channel_count": _channel_count,
    "invalid_pattern": lambda action, n: (
        "For %s, Pattern is required: give the univariate pattern(s) seen in the involved channels, chosen "
        "from the pattern list (for example Spike Anomaly or Level Shift Anomaly). If the channels show "
        "different patterns, list each of them, separated by commas, with the most prominent first." % action),
}


def multi_fields(reason, action, n_channels):
    """Message for a check_fields() failure; reason may hold several problems joined with "+"."""
    msgs = [_FIELD_MESSAGES[r](action, n_channels) if r in _FIELD_MESSAGES
            else "The Channels or Pattern line is not valid for %s." % action
            for r in reason.split("+")]
    if len(msgs) > 1:
        msgs = ["Your answer has %d problems:" % len(msgs)] + ["(%d) %s" % (i + 1, m) for i, m in enumerate(msgs)]
    return " ".join(msgs) + _TAIL
