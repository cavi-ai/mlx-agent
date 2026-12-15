"""Turn named measurements and relative clues into one strict ordering."""
from dataclasses import dataclass
import re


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
    return None


def parse_comparison(lines, query, names):
    """Parse every clause on the requested scale. Keep source order in the model prompt."""
    request = _request(query)
    if request is None:
        return None
    scale, tense, ordinal, reverse = request
    if ordinal not in ORDINALS[:len(names)]:
        return None
    verb = scale.verb
    base_unit = next(unit for unit, factor in scale.units.items() if factor == 1)
    if tense == "was":
        verb = {"is": "was", "weighs": "weighed"}.get(verb, verb)
    measured = re.compile(rf"([A-Za-z]+) {verb} ([1-9][0-9]{{0,8}}) ([a-z]+){scale.suffix}")
    compared = re.compile(rf"([A-Za-z]+) {tense} ([a-z]+) than ([A-Za-z]+)")
    values, before = {}, {name: set() for name in names}
    seen, clues = set(), []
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
                seen.update((a, b))
                clues.append(f"{a} {tense} {scale.relations[0]} than {b}.")
                continue
            amount = measured.fullmatch(clause)
            if not amount or amount[1] not in names or amount[1] in values:
                return None
            name, number, unit = amount.groups()
            if unit.endswith("s") != (number != "1"):
                return None
            factor = scale.units.get(unit.removesuffix("s"))
            if factor is None:
                return None
            value = int(number) * factor
            values[name] = value
            seen.add(name)
            clues.append(f"{name} = {value} {base_unit}{'s' if value != 1 else ''}.")

    if seen != names or len(set(values.values())) != len(values):
        return None
    # Numeric facts constrain only the measured subset. The same solver checks
    # transitive implications, cycles and ambiguity across both types of clue.
    for name, value in values.items():
        before[name].update(other for other, v in values.items() if v < value)
    rank = ORDINALS.index(ordinal)
    if reverse:
        rank = len(names) - rank - 1
    first, last = scale.ends[::-1] if reverse else scale.ends
    clues.append(f"Order the people from {first} to {last}. Who is {ordinal}?")
    return Comparison(before, rank, "\n".join(clues), "measurement" if values else "comparison")
