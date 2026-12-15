"""Present named relations and verify forced choices from explicit facts."""
from dataclasses import dataclass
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


def _choice_parts(question):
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
    return (facts, query) if facts else None


def verified_choice(question):
    parts = _choice_parts(question)
    if not parts:
        return None
    facts, query = parts
    choices = question.choices
    if query.startswith("Who held "):
        return _handoff(facts, query, choices)
    if " has the " in query:
        return _quantity(facts, query, choices)
    return _position(facts, query, choices)


@dataclass(frozen=True)
class SemanticChoice:
    """Only prompt goes to the model. The independent result is for scoring."""

    kind: str
    prompt: str
    proof: str

    def check(self, prediction):
        return self.proof, "matched" if prediction == self.proof else "corrected"


def _scores(lines, query, names):
    request = re.fullmatch(
        r"Who (collected|found|scored|earned|gathered|counted|saved|has) the "
        r"(?:([a-z]+) )?(most|fewest) ([a-z]+)", query,
    )
    if not request:
        return None
    verb, ordinal, direction, unit = request.groups()
    ordinal = ordinal or "first"
    if ordinal not in _ORDINALS[:len(names)] or len(lines) != len(names):
        return None
    values = {}
    for line in lines:
        item = re.fullmatch(rf"([A-Za-z]+) {verb} (0|[1-9][0-9]{{0,11}}) {unit}", line)
        if not item or item[1] not in names or item[1] in values:
            return None
        values[item[1]] = int(item[2])
    if len(set(values.values())) != len(names):
        return None
    # Show the unsorted inputs in source order, regardless of the requested rank.
    table = "\n".join(f"{name} = {value}" for name, value in values.items())
    descending = direction == "most"
    order = "largest to smallest" if descending else "smallest to largest"
    rank = _ORDINALS.index(ordinal)
    prompt = (f"{unit.capitalize()} per person\n{table}\n"
              f"Sort the people by count from {order}. Who is {ordinal} in the sorted list?")
    return SemanticChoice("quantity", prompt, sorted(values, key=values.get, reverse=descending)[rank])


def _events(lines, query, names):
    request = re.fullmatch(r"Who (arrived|finished|started|left|returned) ([a-z]+)", query)
    if not request or request[2] not in (*_ORDINALS[:len(names)], "last"):
        return None
    verb, ordinal = request.groups()
    rank = len(names) - 1 if ordinal == "last" else _ORDINALS.index(ordinal)
    before = {name: set() for name in names}
    seen, clues = set(), []
    for line in lines:
        pair = re.fullmatch(rf"([A-Za-z]+) {verb} (before|after|earlier than|later than) ([A-Za-z]+)", line)
        if not pair or pair[1] not in names or pair[3] not in names:
            return None
        a, relation, b = pair.groups()
        if relation in ("after", "later than"):
            a, b = b, a
        seen.update((a, b))
        before[b].add(a)
        clues.append(f"{a} came before {b}.")
    if seen != names:
        return None
    answer = _forced_rank(names, before, dict.fromkeys(names, ()), rank)
    if answer is None:
        return None
    prompt = "\n".join([*clues, f"List the people from earliest to latest. Who came {ordinal}?"])
    return SemanticChoice("event", prompt, answer)


def _transfers(lines, query, names):
    first = re.fullmatch(r"([A-Za-z]+) (gave|sent|passed|handed) (?:a|the) ([a-z]+) to ([A-Za-z]+)", lines[0])
    if not first or len(lines) != len(names) - 1:
        return None
    chain = [first[1], first[4]]
    verbs = [first[2]]
    for line in lines[1:]:
        link = re.fullmatch(r"([A-Za-z]+) (gave|sent|passed|handed) it to ([A-Za-z]+)", line)
        if not link or link[1] != chain[-1]:
            return None
        chain.append(link[3])
        verbs.append(link[2])
    if set(chain) != names:
        return None
    received = re.fullmatch(rf"Who received the {first[3]} from ([A-Za-z]+)", query)
    sent = re.fullmatch(rf"Who (gave|sent|passed|handed) the {first[3]} to ([A-Za-z]+)", query)
    if received and received[1] in chain[:-1]:
        role, target = "received from", received[1]
        answer = chain[chain.index(target) + 1]
    elif sent and sent[2] in chain[1:] and sent[1] == verbs[chain.index(sent[2]) - 1]:
        role, target = "sent to", sent[2]
        answer = chain[chain.index(target) - 1]
    else:
        return None
    pairs = [f"{b} received from {a}." if received else f"{a} sent to {b}."
             for a, b in zip(chain, chain[1:])]
    return SemanticChoice("transfer", "\n".join([*pairs, f"Who {role} {target}?"]), answer)


def _exclusions(lines, query, names):
    request = re.fullmatch(r"Who has the ([a-z]+)", query)
    if not request:
        return None
    noun = request[1]
    intro = re.fullmatch(rf"Exactly one of ([A-Za-z]+(?:, [A-Za-z]+)+) has the {noun}", lines[0])
    if not intro:
        return None
    pool = intro[1].split(", ")
    if len(pool) != len(names) or set(pool) != names:
        return None
    excluded = []
    for line in lines[1:]:
        pair = re.fullmatch(rf"Neither ([A-Za-z]+) nor ([A-Za-z]+) has (?:it|the {noun})", line)
        single = re.fullmatch(rf"([A-Za-z]+) (?:has no {noun}|does not have (?:it|the {noun}))", line)
        if pair:
            excluded.extend(pair.groups())
        elif single:
            excluded.append(single[1])
        else:
            return None
    if len(excluded) != len(names) - 1 or len(set(excluded)) != len(excluded) or not names.issuperset(excluded):
        return None
    prompt = (f"All names = {', '.join(pool)}\nExcluded names = {', '.join(excluded)}\n"
              "Which name is missing from the excluded names?")
    return SemanticChoice("exclusion", prompt, (names - set(excluded)).pop())


def semantic_choice(question):
    """Normalize complete facts, never an arbitrary prompt that could refer to option positions."""
    parts = _choice_parts(question)
    if not parts:
        return None
    facts, query = parts
    lines = facts.split(". ")
    names = set(question.choices)
    for parse in (_scores, _events, _transfers, _exclusions):
        result = parse(lines, query, names)
        if result is not None:
            return result
    return None
