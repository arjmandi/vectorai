"""Two-role assignment with a direct fallback. A query never sees its edited counterpart."""

import re
from dataclasses import dataclass

import numpy as np

from .freesia import message
from .guten import check

YES = ("yes", "no")
PROBES = (
    "polar",
    "order",
    "reverse",
    "other",
    "positive",
    "negative",
    "emphatic",
    "swap_positive",
    "swap_negative",
)


@dataclass(frozen=True)
class Probe:
    prompt: str
    options: tuple[str, ...]


def past(verb):
    if verb == "buy":
        return "bought"
    if re.search("[^aeiou]y$", verb):
        return verb[:-1] + "ied"
    return verb + ("d" if verb.endswith("e") else "ed")


def roles(question, passage):
    hit = re.fullmatch(r"Did ([A-Z][a-z]+) ([a-z]+) (.+)\?", question.strip())
    if not hit:
        return None
    a, verb, obj = hit.groups()
    people = set(re.findall(r"\b([A-Z][a-z]+) did\b", passage))
    if a not in people or len(people) != 2:
        return None
    (b,) = people - {a}
    return a, b, verb, obj


def swap(text, a, b):
    return re.sub(
        r"\b(?:" + re.escape(a) + "|" + re.escape(b) + r")\b", lambda g: b if g[0] == a else a, text
    )


def probes(question, passage):
    def ask(q, p=passage, labels=YES):
        return Probe(message(q, (p,)), labels)

    out = {
        "polar": ask(question),
        "order": ask(question + " Answer yes or no."),
        "reverse": ask(question + " Answer no or yes."),
    }
    spec = roles(question, passage)
    if spec is None:
        return out
    a, b, verb, obj = spec
    direct = f"Did {b} {verb} {obj}?"
    positive = f"Who {past(verb)} {obj}?"
    negative = f"Who did not {verb} {obj}?"
    swapped = swap(passage, a, b)
    out.update(
        other=ask(direct),
        positive=ask(positive, passage, (a, b)),
        negative=ask(negative, passage, (a, b)),
        emphatic=ask(f"Who did {verb} {obj}?", passage, (a, b)),
        swap_positive=ask(swap(positive, a, b), swapped, (b, a)),
        swap_negative=ask(swap(negative, a, b), swapped, (b, a)),
    )
    check(tuple(out) == PROBES)
    return out


BINARY = {
    "forced": ("polar",),
    "first": ("polar",),
    "order": ("order",),
    "reverse": ("reverse",),
    "balanced": ("order", "reverse"),
    "other": ("other",),
    "polar_difference": ("polar", "other"),
}
SINGLE = {"positive": ("positive",), "negative": ("negative",), "emphatic": ("emphatic",)}
COUPLED = {
    "joint": ("positive", "negative"),
    "joint_emphatic": ("emphatic", "negative"),
    "joint_swap": ("swap_positive", "swap_negative"),
    "symmetric": ("positive", "negative", "swap_positive", "swap_negative"),
}
RECIPES = {**BINARY, **SINGLE, **COUPLED}


def decisions(scores):
    """Last axis holds full sequence and then first-token log likelihood."""
    data = np.asarray(scores)
    check(data.shape == (len(PROBES), 2, 2))
    check(np.isfinite(data[:3]).all() and (np.isfinite(data[3:]).all() or np.isnan(data[3:]).all()))
    answered = np.isfinite(data[3:]).all()
    diff = data[:, 0] - data[:, 1]
    margins = {}
    for rule, probes_used in RECIPES.items():
        total = 0.0
        if not answered and any(t not in PROBES[:3] for t in probes_used):
            total = diff[0, 0]
        else:
            for t in probes_used:
                sign = -1 if t in ("negative", "swap_negative", "other") else 1
                total += sign * diff[PROBES.index(t), int(rule == "first")]
        if rule == "balanced" or (rule == "symmetric" and answered):
            total /= 2
        margins[rule] = float(total)
    return margins
