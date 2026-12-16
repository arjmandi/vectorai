"""Causal display choices and separate reference-dependent diagnostics."""

from fractions import Fraction
from itertools import combinations, permutations

from .damage import f1, safe

LIMITS = (0, 5, 10, 25, 50, 75, 100)
TOLERANCE = {f"{kind}_{v}": Fraction(v, 100) for kind in ("past", "last") for v in LIMITS}


def orders(kind):
    if kind == "found":
        return [(0, 1, 2)]
    if kind in ("given", "book"):
        out = []
        for order in permutations(range(4)):
            out.append(tuple(sum(1 << j for j in order[:i]) for i in range(1, 5)))
        return out if kind == "given" else out[:1]
    raise ValueError("Check sequence")


def edges(kind):
    if kind == "found":
        return [(0, 1), (1, 2)]
    if kind == "given":
        return [(a, a | (1 << i)) for a in range(16) for i in range(4) if not a & (1 << i)]
    raise ValueError("Check panel")


def relatives(kind):
    """All possible ancestors, including the empty-cube intervention for one-step analysis."""
    if kind == "found":
        return list(combinations(range(3), 2))
    if kind == "given":
        return [(a, b) for a, b in combinations(range(16), 2) if a & b == a]
    raise ValueError("Check panel")


def similarity(bags, links):
    x = {(k, k): Fraction(bool(v)) for k, v in bags.items()}
    for a, b in links:
        x[a, b] = x[b, a] = f1(bags[a], bags[b])
    return x


def choices(order, abstain, risk, similar):
    """All scores used at step t involve answers available by t."""
    if not order or len(order) != len(set(order)):
        raise ValueError("Each issued response must occur at most once")
    old = [order[0]]
    methods = {
        name: old.copy()
        for name in (*TOLERANCE, "first", "latest", "first_known", "last_known", "consensus")
    }
    for k, j in enumerate(order[1:], 1):
        previous = methods["first_known"][-1]
        methods["first"].append(order[0])
        methods["latest"].append(j)
        methods["first_known"].append(j if abstain[previous] else previous)
        methods["last_known"].append(methods["last_known"][-1] if abstain[j] else j)
        read = order[: k + 1]
        methods["consensus"].append(
            max(reversed(read), key=lambda i, read=read: sum(similar[i, z] for z in read))
        )
        for name, threshold in TOLERANCE.items():
            history = methods[name]
            accept = safe(history, j, risk, threshold, adjacent=name.startswith("last_"))
            history.append(j if accept else history[-1])
    return methods


def diagnostic(order, grades):
    return [max(reversed(order[: k + 1]), key=grades.__getitem__) for k in range(len(order))]


def pattern(order, series, grades, risks, answers, threshold=None):
    if len(order) != len(series) or any(t not in order[: k + 1] for k, t in enumerate(series)):
        raise ValueError("An answer came from a future view")
    initial = grades[series[0]]
    final = grades[series[-1]]
    pairs = list(combinations(series, 2))
    down = max((grades[i] - grades[j] for i, j in pairs), default=Fraction())
    largest = max((risks[i, j] for i, j in pairs), default=Fraction())
    if down > largest:
        raise ArithmeticError("The true loss exceeds its bound")
    now = [(series[k - 1], series[k]) for k in range(1, len(series))]
    certified = threshold is not None
    peak = max(grades[t] for t in order)
    return dict(
        first=float(initial),
        final=float(final),
        gain=float(final - initial),
        improved=int(final > initial),
        harmed=int(final < initial),
        falls=int(down > 0),
        lost=float(max(Fraction(), down)),
        risk=float(largest),
        violated=int(certified and largest > threshold),
        excess=int(certified and down > threshold),
        actual_up=sum(grades[i] < grades[j] for i, j in now),
        actual_down=sum(grades[i] > grades[j] for i, j in now),
        changes=sum(answers[i] != answers[j] for i, j in now),
        switched=sum(i != j for i, j in now),
        last=int(series[-1] == order[-1]),
        regret=float(peak - final),
        missed=int(final < peak),
    )
