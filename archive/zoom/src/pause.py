"""Stop asking for replacements once no different bag can be accepted."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

from .damage import loss


@dataclass(frozen=True)
class Visit:
    tokens: tuple
    abstained: bool


def terminal(size, tolerance):
    if size < 0 or not 0 <= tolerance <= 1:
        raise ValueError("Check current length and loss allowance")
    return size > 0 and tolerance < Fraction(1, 2 * size + 1)


def walk(order, cap, read, stop=True, risk=loss):
    """The callback is the only access to a purchased answer and carries no grades."""
    if not order or len(order) != len(set(order)):
        raise ValueError("Check requested views")
    accepted = []
    seen = []
    current = None
    for i, step in enumerate(order):
        tokens = read(step).tokens
        if not i or (
            Counter(tokens) != Counter(current) and all(risk(old, tokens) <= cap for old in seen)
        ):
            new = step
            current = tokens
            seen.append(tokens)
        accepted.append(new)
        if stop and terminal(len(current), cap):
            accepted.extend([new] * (len(order) - len(accepted)))
            break
    return accepted


def simple(order, method, read):
    if not order:
        raise ValueError("Empty visit")
    if method == "initial":
        read(order[0])
        return order[0]
    if method == "final":
        read(order[-1])
        return order[-1]
    if method == "until_known":
        for step in order:
            if not read(step).abstained:
                return step
        return order[-1]
    if method == "jump":
        if read(order[0]).abstained and len(order) > 1:
            read(order[-1])
            return order[-1]
        return order[0]
    if method == "update":
        for step in order:
            read(step)
        return order[-1]
    raise ValueError("Unknown stopping rule")
