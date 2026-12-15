"""Check complete, explicit integer calculations without executing input."""
import re


_REQUEST = re.compile(
    r"(?:(?:calculate|compute|evaluate|what[ \t]+is)[ \t]+)?"
    r"([0-9()+*/ \t-]+)[.?]?(?:[ \t]+reply with one integer\.)?",
    re.IGNORECASE | re.ASCII,
)
_PRECEDENCE = {"+": 1, "-": 1, "*": 2, "/": 2}
_LIMIT = 10**12


def _calculate(tokens):
    """Parse bounded, left-associative operations. Every division must be exact."""
    pos = 0

    def expression(minimum=1, depth=0):
        nonlocal pos
        if depth > 8 or pos >= len(tokens):
            raise ValueError
        first = tokens[pos]
        pos += 1
        if first == "(":
            value = expression(depth=depth + 1)
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError
            pos += 1
        elif first.isdigit() and len(first) <= 12 and (first == "0" or not first.startswith("0")):
            value = int(first)
        else:
            raise ValueError
        while pos < len(tokens) and _PRECEDENCE.get(tokens[pos], 0) >= minimum:
            op = tokens[pos]
            pos += 1
            right = expression(_PRECEDENCE[op] + 1, depth)
            if op == "+":
                value += right
            elif op == "-":
                value -= right
            elif op == "*":
                value *= right
            elif not right or value % right:
                raise ValueError
            else:
                value //= right
            if abs(value) >= _LIMIT:
                raise ValueError
        return value

    result = expression()
    if pos != len(tokens):
        raise ValueError
    return result


def explicit_result(question):
    """Return a format-safe result only for a complete explicit calculation."""
    if not question.max_digits or len(question.prompt) > 256:
        return None
    match = _REQUEST.fullmatch(question.prompt.strip())
    if not match:
        return None
    tokens = re.findall(r"[0-9]+|[()+*/-]", match[1])
    if len(tokens) > 63 or not any(t in _PRECEDENCE for t in tokens):
        return None
    try:
        value = str(_calculate(tokens))
    except ValueError:
        return None
    return value if question.accepts(value) else None


def verify_arithmetic(question, answer):
    """Return the answer and a status. Never infer an equation from prose or a draft."""
    value = explicit_result(question)
    if value is None:
        return answer, "unchecked"
    return value, "matched" if answer == value else "corrected"
