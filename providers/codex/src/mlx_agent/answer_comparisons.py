"""Turn named measurements and relative clues into one strict ordering."""
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
import re

from .answer_wording import normalize_comparison


ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")


@dataclass(frozen=True)
class Comparison:
    before: dict[str, set[str]]
    rank: int
    prompt: str
    kind: str


@dataclass(frozen=True)
class _Scale:
    # In increasing numerical order. A shorter elapsed time means a faster result.
    ends: tuple[str, str]
    relations: tuple[str, str]
    units: dict[str, int]
    verb: str
    suffix: str = ""


_TIME = _Scale(("fastest", "slowest"), ("faster", "slower"),
               {"millisecond": 1, "second": 1000, "minute": 60000, "hour": 3600000}, "took")
_COST = _Scale(("least", "most"), ("less", "more"), {"cent": 1, "dollar": 100}, "paid")
_SCALES = (
    _TIME,
    _Scale(("shortest", "tallest"), ("shorter", "taller"),
           {"centimeter": 1, "meter": 100}, "is", " tall"),
    _Scale(("youngest", "oldest"), ("younger", "older"), {"year": 1}, "is", " old"),
    _Scale(("lightest", "heaviest"), ("lighter", "heavier"), {"gram": 1, "kilogram": 1000}, "weighs"),
)


def _request(query):
    match = re.fullmatch(r"Who (is|was) (?:the )?(?:([a-z]+) )?([a-z]+)", query)
    if match:
        for scale in _SCALES:
            if match[3] in scale.ends:
                return scale, match[1], match[2] or "first", match[3] == scale.ends[1]
    elapsed = re.fullmatch(r"Who took the (?:([a-z]+) )?(shortest|longest) time", query)
    if elapsed:
        return _TIME, "was", elapsed[1] or "first", elapsed[2] == "longest"
    cost = re.fullmatch(r"(?:Who (paid|spent)|Which item cost) the (?:([a-z]+) )?(least|most)", query)
    if cost:
        return _COST, cost[1] or "cost", cost[2] or "first", cost[3] == "most"
    return None


def _amount(scale, number, unit):
    if unit.endswith("s") != (number != "1"):
        return None
    factor = scale.units.get(unit.removesuffix("s"))
    if factor is None:
        return None
    return int(number) * factor


def _fits_whole_units(before, values):
    """Each strict step must leave at least one count or cent of room."""
    amounts = {}
    try:
        for name in TopologicalSorter(before).static_order():
            minimum = 1 + max((amounts[other] for other in before[name]), default=-1)
            amounts[name] = values.get(name, minimum)
            if amounts[name] < minimum:
                return False
    except CycleError:
        return False
    return True


def _order(names, values, before, ordinal, reverse, prompt, kind):
    # Numeric facts constrain only the measured subset. The same solver checks
    # transitive implications, cycles and ambiguity across both types of clue.
    seen = set(values)
    for name, earlier in before.items():
        if earlier:
            seen.add(name)
            seen.update(earlier)
    if seen != names or len(set(values.values())) != len(values):
        return None
    for name, value in values.items():
        before[name].update(other for other, v in values.items() if v < value)
    if kind in ("quantity", "cost") and 0 < len(values) < len(names) and not _fits_whole_units(before, values):
        return None
    rank = ORDINALS.index(ordinal)
    if reverse:
        rank = len(names) - rank - 1
    return Comparison(before, rank, prompt, kind)


def _counts(lines, request, names):
    verb, ordinal, direction, unit = request.groups()
    ordinal = ordinal or "first"
    if ordinal not in ORDINALS[:len(names)]:
        return None
    measured = re.compile(rf"([A-Za-z]+) {verb} (0|[1-9][0-9]{{0,11}}) ([a-z]+)")
    relative = re.compile(rf"([A-Za-z]+) {verb} (more|fewer) {unit} than ([A-Za-z]+)")
    values, before = {}, {name: set() for name in names}
    clues = [f"{unit.capitalize()} per person"]
    for line in lines:
        pair = relative.fullmatch(line)
        if pair:
            a, relation, b = pair.groups()
            if a not in names or b not in names or a == b:
                return None
            if relation == "more":
                a, b = b, a
            before[b].add(a)
            clues.append(f"{a} has fewer than {b}.")
            continue
        item = measured.fullmatch(line)
        if not item or item[1] not in names or item[1] in values:
            return None
        name, number, noun = item.groups()
        if noun != unit and not (number == "1" and noun + "s" == unit):
            return None
        values[name] = int(number)
        clues.append(f"{name} = {number}")
    reverse = direction == "most"
    order = "largest to smallest" if reverse else "smallest to largest"
    clues.append(f"Sort the people by count from {order}. Who is {ordinal} in the sorted list?")
    return _order(names, values, before, ordinal, reverse, "\n".join(clues), "quantity")


def _durations(lines, request, names):
    ordinal, direction, total, activities, combined = request.groups()
    ordinal = ordinal or "first"
    if ordinal not in ORDINALS[:len(names)] or bool(total) == bool(combined):
        return None
    parts = re.split(r", | and ", activities)
    if len(set(parts)) != len(parts) or len(lines) != len(names):
        return None
    rows = {}
    for line in lines:
        name, _, body = line.partition(" spent ")
        if name not in names or name in rows:
            return None
        times = {}
        for part in re.split(r", | and ", body):
            chunk = re.fullmatch(r"(0|[1-9][0-9]{0,8}) ([a-z]+) ([a-z]+ing)", part)
            if not chunk or chunk[3] not in parts or chunk[3] in times:
                return None
            duration = _amount(_TIME, chunk[1], chunk[2])
            if duration is None:
                return None
            times[chunk[3]] = duration
        if len(times) != len(parts):
            return None
        rows[name] = [times[part] for part in parts]
    values = {name: sum(times) for name, times in rows.items()}
    # Use the largest exact common unit. Show the terms, never the computed sum.
    factor, unit = max((factor, unit) for unit, factor in _TIME.units.items()
                       if all(t % factor == 0 for times in rows.values() for t in times))
    clues = [f"Time in {unit}s for {' + '.join(parts)}"]
    for name, times in rows.items():
        clues.append(f"{name} = " + " + ".join(str(t // factor) for t in times))
    reverse = direction == "most"
    order = "largest to smallest" if reverse else "smallest to largest"
    clues.append(f"Add each person's times. Order the totals from {order}. Who is {ordinal}?")
    return _order(names, values, {name: set() for name in names}, ordinal, reverse, "\n".join(clues), "duration")


def parse_comparison(lines, query, names):
    """Parse every clause on the requested scale. Keep source order in the model prompt."""
    lines, query = normalize_comparison(lines, query)
    counts = re.fullmatch(
        r"(?:Who|Which person) (collected|found|scored|earned|gathered|counted|saved|has|ran|walked|"
        r"swam|completed|read|wrote|made|built|sold|won|picked|planted|baked) the "
        r"(?:([a-z]+) )?(most|fewest) ([a-z]+)", query,
    )
    if counts:
        return _counts(lines, counts, names)
    duration = re.fullmatch(
        r"Who spent the (?:([a-z]+) )?(most|least) (total )?time "
        r"([a-z]+ing(?:, [a-z]+ing)? and [a-z]+ing)( combined| in total)?", query,
    )
    if duration:
        return _durations(lines, duration, names)
    request = _request(query)
    if request is None:
        return None
    scale, tense, ordinal, reverse = request
    if ordinal not in ORDINALS[:len(names)]:
        return None
    verb = tense if scale is _COST else scale.verb
    base_unit = next(unit for unit, factor in scale.units.items() if factor == 1)
    if tense == "was":
        verb = {"is": "was", "weighs": "weighed"}.get(verb, verb)
    measured = re.compile(rf"([A-Za-z]+) {verb} (0|[1-9][0-9]{{0,8}}) ([a-z]+){scale.suffix}")
    compared = re.compile(rf"([A-Za-z]+) {tense} ([a-z]+) than ([A-Za-z]+)")
    values, before = {}, {name: set() for name in names}
    clues = []
    for sentence in lines:
        for clause in sentence.split(" and "):
            pair = compared.fullmatch(clause)
            if pair:
                a, relation, b = pair.groups()
                if a not in names or b not in names or relation not in scale.relations or a == b:
                    return None
                if relation == scale.relations[1]:
                    a, b = b, a
                before[b].add(a)
                clues.append(f"{a} {tense} {scale.relations[0]} than {b}.")
                continue
            amount = measured.fullmatch(clause)
            if amount:
                name, number, unit = amount.groups()
                if number == "0" and scale is not _COST:
                    return None
                value = _amount(scale, number, unit)
            elif scale is _COST and (price := re.fullmatch(
                rf"([A-Za-z]+) {verb} \$(0|[1-9][0-9]{{0,8}})(?:\.([0-9]{{2}}))?", clause,
            )):
                name = price[1]
                value = 100 * int(price[2]) + int(price[3] or 0)
            else:
                return None
            if value is None or name not in names or name in values:
                return None
            values[name] = value
            clues.append(f"{name} = {value} {base_unit}{'s' if value != 1 else ''}.")

    first, last = scale.ends[::-1] if reverse else scale.ends
    if scale is _COST:
        clues.append(f"Order the amounts from {first} to {last}. Which name is {ordinal}?")
        kind = "cost"
    else:
        clues.append(f"Order the people from {first} to {last}. Who is {ordinal}?")
        kind = "measurement" if values else "comparison"
    return _order(names, values, before, ordinal, reverse, "\n".join(clues), kind)
