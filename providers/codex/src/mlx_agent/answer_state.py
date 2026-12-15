"""Bounded running balances as context for a single repeated-count question."""
import re


_COUNT = r"(?:0|[1-9][0-9]{0,8})"
_GAIN = ("enter", "arrive", "join", "board", "are added", "is added", "are deposited", "is deposited")
_LOSS = ("exit", "depart", "leave", "are removed", "is removed", "are withdrawn", "is withdrawn",
         "are spent", "is spent")
_CHANGE = "|".join((*_GAIN, *_LOSS))
_STOCK = re.compile(
    rf"(?:a|an|the) [a-z]+ (?:starts with|begins with|holds|has) "
    rf"(?P<start>{_COUNT}) (?P<unit>[a-z]+)\. "
    rf"(?:(?:at|during|on) )?(?:each|every) (?P<cycle>[a-z]+) "
    rf"(?P<first>{_COUNT}) (?:(?P=unit) )?(?P<op1>{_CHANGE}) and "
    rf"(?P<second>{_COUNT}) (?:(?P=unit) )?(?P<op2>{_CHANGE})\. "
    rf"how many (?P=unit) (?:remain|are left|are there|are aboard) after "
    rf"(?P<rounds>[1-9][0-9]?) (?P=cycle)s\?(?: reply with one integer\.)?",
    re.IGNORECASE | re.ASCII,
)


def running_balances(question):
    """Recognize one stock, two ordered changes and a count of the same cycle."""
    if not question.max_digits or len(question.prompt) > 512:
        return ()
    match = _STOCK.fullmatch(question.prompt.strip())
    if not match or int(match["rounds"]) > 32:
        return ()
    balance = int(match["start"])
    balances = [balance]
    changes = [int(match[amount]) * (1 if match[op].lower() in _GAIN else -1)
               for amount, op in (("first", "op1"), ("second", "op2"))]
    for _ in range(int(match["rounds"])):
        for delta in changes:
            balance += delta
            if balance < 0:
                return ()
        balances.append(balance)
    return tuple(balances) if question.accepts(str(balance)) else ()
