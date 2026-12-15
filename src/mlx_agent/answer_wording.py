"""Reduce complete, equivalent wordings to the existing comparison grammar."""
import re


_NAME = r"[A-Za-z]+"
_PRICE = r"(?:\$[0-9]+(?:\.[0-9]{2})?|[0-9]+ (?:dollars?|cents?))"
_SUBJECT = r"receipt|bill|invoice|fare|fee|ticket"
_RANK = r"(?:([a-z]+) )?(highest|lowest|largest|smallest|cheapest|most expensive)"
_TIME = r"(?:before|after|by) (?:noon|midnight|sunrise|sunset|lunch)"
_INTERVAL = r"[0-9]+ (?:milliseconds?|seconds?|minutes?|hours?)"
_ACTIVITIES = {
    "walked": "walking", "ran": "running", "cycled": "cycling", "hiked": "hiking",
    "swam": "swimming", "studied": "studying", "worked": "working", "practiced": "practicing",
}


def _prices(lines, query):
    request = re.fullmatch(rf"Whose ({_SUBJECT}) (?:had|showed) the {_RANK} total", query)
    if not request:
        request = re.fullmatch(rf"Whose ({_SUBJECT})(?: total)? was (?:the )?{_RANK}", query)
    if request:
        noun, ordinal, direction = request.groups()
    else:
        request = re.fullmatch(rf"Who had the {_RANK} ({_SUBJECT})(?: total)?", query)
        if not request:
            return None
        ordinal, direction, noun = request.groups()
    owner = rf"({_NAME})['’]s {noun}"
    measured = re.compile(rf"{owner} (?:came to|totaled|totalled|was|showed|cost|total was) ({_PRICE})")
    relative = re.compile(
        rf"{owner} was (cheaper|lower|less expensive|higher|more expensive) than ({_NAME})['’]s(?: {noun})?"
    )
    normalized = []
    for line in lines:
        if amount := measured.fullmatch(line):
            normalized.append(f"{amount[1]} cost {amount[2]}")
        elif pair := relative.fullmatch(line):
            relation = "more" if pair[2] in ("higher", "more expensive") else "less"
            normalized.append(f"{pair[1]} cost {relation} than {pair[3]}")
        else:
            return None
    extreme = "most" if direction in ("highest", "largest", "most expensive") else "least"
    return normalized, f"Which item cost the {ordinal or 'first'} {extreme}"


def _window(text):
    """Extract one explicit time window from the beginning or end of a clause."""
    leading = re.fullmatch(rf"({_TIME}), (.+)", text, re.IGNORECASE)
    if leading:
        return leading[1].lower(), leading[2]
    trailing = re.fullmatch(rf"(.+) ({_TIME})", text)
    return (trailing[2], trailing[1]) if trailing else (None, text)


def _scoped_counts(lines, query):
    window, body = _window(query)
    request = re.fullmatch(
        r"(?:[Ww]ho|[Ww]hich (?:player|person|participant)) ([a-z]+) the "
        r"(?:([a-z]+) )?(most|fewest) ([a-z]+)", body,
    )
    if not request:
        return None
    verb, ordinal, direction, noun = request.groups()
    # Only these tasks treat solving and completing as the same action.
    completion = ("finished", "completed", "solved")
    equivalent = noun in ("puzzles", "riddles", "problems") and verb in completion
    if not window and not equivalent:
        return None
    action = "completed" if equivalent else verb
    normalized = []
    for line in lines:
        scope, claim = _window(line)
        item = re.fullmatch(rf"({_NAME}) ([a-z]+) ([0-9]+) ([a-z]+)", claim)
        if not item or scope != window or item[2] not in (completion if equivalent else (verb,)):
            return None
        normalized.append(f"{item[1]} {action} {item[3]} {item[4]}")
    return normalized, f"Who {action} the {ordinal or 'first'} {direction} {noun}"


def _including_rest(lines, query):
    request = re.fullmatch(
        r"Who (?:took|had) the (?:([a-z]+) )?(longest|shortest) (?:total )?time,? including rest", query,
    )
    if not request:
        return None
    stages = re.compile(
        rf"({_NAME}) ([a-z]+) for ({_INTERVAL})(?:,? then| and then| and) rested for ({_INTERVAL})"
    )
    normalized = []
    activity = None
    for line in lines:
        item = stages.fullmatch(line)
        if not item or item[2] not in _ACTIVITIES:
            return None
        if activity is not None and _ACTIVITIES[item[2]] != activity:
            return None
        activity = _ACTIVITIES[item[2]]
        normalized.append(f"{item[1]} spent {item[3]} {activity} and {item[4]} resting")
    direction = "most" if request[2] == "longest" else "least"
    return normalized, f"Who spent the {request[1] or 'first'} {direction} total time {activity} and resting"


def normalize_comparison(lines, query):
    """Keep unsupported questions intact. Never discard a partial match."""
    for extract in (_prices, _including_rest, _scoped_counts):
        if result := extract(lines, query):
            return result
    return lines, query
