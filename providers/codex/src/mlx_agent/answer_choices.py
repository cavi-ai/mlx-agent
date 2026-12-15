"""Resolve a small, explicit grammar of ordering questions without model output."""
import re


_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")
_COUNTS = ("One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight")
_OFFSETS = {"immediately": 1, "one step": 1, **{f"{n.lower()} steps": i for i, n in enumerate(_COUNTS[1:], 2)}}
_AXES = {
    "top": ("bottom", ("above", "over"), ("below", "under")),
    "left": ("right", ("left of",), ("right of",)),
    "start": ("end", ("before",), ("after",)),
}


def _forced_rank(choices, prerequisites, forbidden, rank):
    """Keep possible occupants of the requested rank across all complete orders."""
    # Future eligibility depends only on which items have already been placed.
    # Merge prefixes with the same members, visiting at most 2**8 subsets.
    states = {frozenset(): set()}
    for position in range(len(choices)):
        following = {}
        for placed, answers in states.items():
            for name in choices:
                if name in placed or position in forbidden[name] or not prerequisites[name] <= placed:
                    continue
                occupants = following.setdefault(placed | {name}, set())
                occupants.update({name} if position == rank else answers)
        states = following
    possible = states.get(frozenset(choices), set())
    return next(iter(possible)) if len(possible) == 1 else None


def _position(facts, query, choices):
    edge = re.fullmatch(r"What is the (highest|lowest|leftmost|rightmost) ([a-z]+)", query)
    place = re.fullmatch(r"Which ([a-z]+) is ([a-z]+) from the ([a-z]+)", query)
    if edge:
        noun, ordinal = edge[2], "first"
        origin = {"highest": "top", "lowest": "bottom", "leftmost": "left", "rightmost": "right"}[edge[1]]
    elif place and place[2] in _ORDINALS:
        noun, ordinal, origin = place.groups()
    else:
        return None
    for start, (end, forward, backward) in _AXES.items():
        if origin in (start, end):
            break
    else:
        return None
    rank = _ORDINALS.index(ordinal)
    if origin == end:
        rank = len(choices) - rank - 1

    before = {name: set() for name in choices}
    forbidden = {name: set() for name in choices}
    seen = set()
    for fact in facts.split(". "):
        pair = re.fullmatch(rf"The ([A-Za-z]+) {noun} is ([a-z]+(?: of)?) the ([A-Za-z]+) {noun}", fact)
        if pair:
            a, relation, b = pair.groups()
            if a not in choices or b not in choices or relation not in forward + backward:
                return None
            if relation in backward:
                a, b = b, a
            before[b].add(a)
            seen.update((a, b))
            continue
        exclusion = re.fullmatch(rf"The ([A-Za-z]+) {noun} is not ([a-z]+) from the ({start}|{end})", fact)
        if not exclusion or exclusion[1] not in choices or exclusion[2] not in _ORDINALS[:len(choices)]:
            return None
        index = _ORDINALS.index(exclusion[2])
        forbidden[exclusion[1]].add(index if exclusion[3] == start else len(choices) - index - 1)
        seen.add(exclusion[1])
    if seen == set(choices) and 0 <= rank < len(choices):
        return _forced_rank(choices, before, forbidden, rank)
    return None


def _quantity(facts, query, choices):
    match = re.fullmatch(r"Which ([a-z]+) has the (?:([a-z]+) )?(most|fewest) ([a-z]+)", query)
    if not match:
        return None
    noun, ordinal, direction, unit = match.groups()
    ordinal = ordinal or "first"
    if ordinal not in _ORDINALS[:len(choices)]:
        return None
    header = f"{_COUNTS[len(choices) - 1]} {noun}s contain {unit}. "
    # Only a shared heading or an earlier quantity in the same list supplies a missing unit.
    implicit = facts.startswith(header)
    values = {}
    pattern = re.compile(rf"[Tt]he ([A-Za-z]+) {noun} has (0|[1-9][0-9]{{0,11}})(?: ([a-z]+))?")
    for sentence in facts.removeprefix(header).split(". "):
        for i, clause in enumerate(re.split(r", and |, | and ", sentence)):
            item = pattern.fullmatch(clause)
            if not item or item[1] in values or item[1] not in choices:
                return None
            if item[3] != unit and not (item[3] is None and (implicit or i > 0)):
                return None
            values[item[1]] = int(item[2])
    if len(set(values.values())) != len(choices):
        return None
    order = sorted(values, key=values.get, reverse=direction == "most")
    return order[_ORDINALS.index(ordinal)]


def _handoff(facts, query, choices):
    match = re.fullmatch(r"Who held the ([a-z]+) (immediately|[a-z]+ steps?) (before|after) ([A-Za-z]+)", query)
    if not match or match[2] not in _OFFSETS or match[4] not in choices:
        return None
    route = re.fullmatch(
        rf"(?:A|The) {match[1]} travels from ([A-Za-z]+ to [A-Za-z]+(?:, then to [A-Za-z]+)*)", facts,
    )
    if not route:
        return None
    names = re.split(r", then to | to ", route[1])
    if len(names) != len(choices) or set(names) != set(choices):
        return None
    delta = _OFFSETS[match[2]]
    index = names.index(match[4]) + (delta if match[3] == "after" else -delta)
    return names[index] if 0 <= index < len(names) else None


def verified_choice(question):
    """Require the complete prompt and the response format to agree on the domain."""
    choices = question.choices
    if not 2 <= len(choices) <= 8 or len(question.prompt) > 4096:
        return None
    if len({s.casefold() for s in choices}) != len(choices):
        return None
    body, separator, options = question.prompt.partition("? Reply with one of ")
    if not separator or not options.endswith("."):
        return None
    labels = options[:-1].split(", ")
    if len(labels) != len(choices) or set(labels) != set(choices):
        return None
    facts, _, query = body.rpartition(". ")
    if not facts:
        return None
    if query.startswith("Who held "):
        return _handoff(facts, query, choices)
    if " has the " in query:
        return _quantity(facts, query, choices)
    return _position(facts, query, choices)
