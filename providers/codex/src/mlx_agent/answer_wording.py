"""Reduce complete, equivalent wordings to the existing comparison grammar."""
from dataclasses import dataclass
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


@dataclass(frozen=True)
class _Fact:
    """One complete source clause and its bound subject, action and measurement."""
    source: str
    owner: str
    action: str
    amount: str
    unit: str
    scope: str | None = None

    @classmethod
    def measurement(cls, source, owner, action, value):
        if value.startswith("$"):
            return cls(source, owner, action, value[1:], "$")
        amount, unit = value.split()
        return cls(source, owner, action, amount, unit)

    @property
    def value(self):
        return "$" + self.amount if self.unit == "$" else f"{self.amount} {self.unit}"


def _owner(subject, noun, *, allow_short=False):
    """Resolve both 'Mae's fare' and 'the fare for Mae' against the requested noun."""
    possessive = rf"({_NAME})['’]s" + (rf"(?: {noun})?" if allow_short else f" {noun}")
    match = (re.fullmatch(possessive, subject)
             or re.fullmatch(rf"[Tt]he (?:total (?:on|of) the )?{noun} for ({_NAME})", subject))
    return match[1] if match else None


def _prices(lines, query):
    request = re.fullmatch(rf"Whose ({_SUBJECT}) (?:had|showed) the {_RANK} total", query)
    if not request:
        request = re.fullmatch(rf"Whose ({_SUBJECT})(?: total)? was (?:the )?{_RANK}", query)
    if request:
        noun, ordinal, direction = request.groups()
    else:
        request = re.fullmatch(rf"(?:Who|Which person) had the {_RANK} ({_SUBJECT})(?: total)?", query)
        if not request:
            return None
        ordinal, direction, noun = request.groups()
    measured = re.compile(rf"(.+?) (?:came to|totaled|totalled|was|showed|cost|total was) ({_PRICE})")
    relative = re.compile(
        r"(.+) was (cheaper|lower|less|less expensive|higher|more|more expensive) than (.+)"
    )
    addressed = re.compile(rf"For ({_NAME}), the {noun} came to ({_PRICE})")
    received = re.compile(rf"({_NAME}) received an? {noun} totall?ing ({_PRICE})")
    paid = re.compile(rf"({_NAME}) paid (more|less) for the {noun} than ({_NAME}) did")
    cost = re.compile(r"(.+) cost (less|more) than (.+)")
    normalized = []
    for line in lines:
        item = addressed.fullmatch(line) or received.fullmatch(line) or measured.fullmatch(line)
        if item:
            owner = _owner(item[1], noun) if item.re is measured else item[1]
            if not owner:
                return None
            fact = _Fact.measurement(line, owner, noun, item[2])
            normalized.append(f"{fact.owner} cost {fact.value}")
            continue
        if pair := paid.fullmatch(line):
            normalized.append(f"{pair[1]} cost {pair[2]} than {pair[3]}")
            continue
        pair = relative.fullmatch(line) or cost.fullmatch(line)
        if not pair:
            return None
        left = _owner(pair[1], noun)
        right = _owner(pair[3], noun, allow_short=True)
        if not left or not right:
            return None
        relation = "more" if pair[2] in ("higher", "more", "more expensive") else "less"
        normalized.append(f"{left} cost {relation} than {right}")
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
    if not window and not equivalent and not any(" a total of " in line for line in lines):
        return None
    action = "completed" if equivalent else verb
    normalized = []
    for line in lines:
        scope, claim = _window(line)
        item = re.fullmatch(rf"({_NAME}) ([a-z]+) (?:a total of )?([0-9]+) ([a-z]+)", claim)
        if not item and equivalent and window:
            item = (re.fullmatch(rf"({_NAME}) had (solved|finished|completed) ([0-9]+) ([a-z]+)", claim)
                    or re.fullmatch(rf"({_NAME}) (solved|finished|completed) ([0-9]+) ([a-z]+) in all", claim))
        if not item:
            return None
        fact = _Fact(line, *item.groups(), scope)
        if fact.scope != window or fact.action not in (completion if equivalent else (verb,)):
            return None
        normalized.append(f"{fact.owner} {action} {fact.value}")
    return normalized, f"Who {action} the {ordinal or 'first'} {direction} {noun}"


def _activity_and_rest(line):
    after = re.fullmatch(rf"({_NAME}) rested for ({_INTERVAL}) after ([a-z]+ing) for ({_INTERVAL})", line)
    if after and after[3] in _ACTIVITIES.values():
        return after[1], after[3], after[4], after[2]
    pause = re.fullmatch(rf"({_NAME}) ([a-z]+) for ({_INTERVAL}) before taking an? "
                         r"([0-9]+)-(millisecond|second|minute|hour) break", line)
    if pause and pause[2] in _ACTIVITIES:
        unit = pause[5] if pause[4] == "1" else pause[5] + "s"
        return pause[1], _ACTIVITIES[pause[2]], pause[3], f"{pause[4]} {unit}"
    stages = re.fullmatch(
        rf"({_NAME}) ([a-z]+) for ({_INTERVAL})(?:,? then| and then| and) rested for ({_INTERVAL})", line,
    )
    if stages and stages[2] in _ACTIVITIES:
        return stages[1], _ACTIVITIES[stages[2]], stages[3], stages[4]
    spent = re.fullmatch(
        rf"({_NAME}) spent ({_INTERVAL}) ([a-z]+ing)(?:,? followed by| and) ({_INTERVAL}) (?:of rest|resting)", line,
    )
    if spent and spent[3] in _ACTIVITIES.values():
        return spent[1], spent[3], spent[2], spent[4]
    return None


def _including_rest(lines, query):
    request = re.fullmatch(
        r"Who (?:took|had) the (?:([a-z]+) )?(longest|shortest) (?:total )?time,? including rest", query,
    )
    if request:
        ordinal, direction = request.groups()
        activity = None
    else:
        named = re.fullmatch(
            r"Whose (?:combined|total) time for ([a-z]+ing) and (?:rest|resting) was "
            r"(?:the )?(?:([a-z]+) )?(longest|shortest)", query,
        )
        if not named:
            return None
        activity, ordinal, direction = named.groups()
    normalized = []
    for line in lines:
        item = _activity_and_rest(line)
        if not item:
            return None
        name, action, elapsed, rest = item
        if activity is not None and action != activity:
            return None
        activity = action
        work = _Fact.measurement(line, name, action, elapsed)
        pause = _Fact.measurement(line, name, "resting", rest)
        normalized.append(f"{work.owner} spent {work.value} {work.action} and {pause.value} {pause.action}")
    extreme = "most" if direction == "longest" else "least"
    return normalized, f"Who spent the {ordinal or 'first'} {extreme} total time {activity} and resting"


def normalize_comparison(lines, query):
    """Keep unsupported questions intact. Never discard a partial match."""
    for extract in (_prices, _including_rest, _scoped_counts):
        if result := extract(lines, query):
            return result
    return lines, query
