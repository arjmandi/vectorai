"""Compose a second question with a validated previous answer. No perturbation labels."""

from dataclasses import dataclass

import numpy as np
from rapidfuzz.fuzz import ratio

from .follow import locations, version, views

THRESHOLDS = {"character": 0.85, "bge": 0.90, "quora": 0.50}
BASIC = ("fresh", "typed", "copy", "identical")
SCHEDULES = (*BASIC, *THRESHOLDS, "compose", "without_facts", "fallback", "parsed", "uncertain")


def signature(program):
    f = program.frame
    if not f.count or program.operation == "unknown":
        return None
    return (program.operation, tuple(f.named), f.count, f.left, f.right)


def status(q, prior, old, new):
    # A previous response may have valid offsets but be wrong. Check only its provenance.
    if prior.source != version(q) or not prior.reply[0] or not prior.reply[1]:
        return "absent"
    try:
        locations(prior.reply, views(q))
    except (ValueError, KeyError, TypeError, IndexError):
        return "absent"
    if q.question == prior.question:
        return "identical"
    y = signature(new)
    if y is None:
        return "unresolved"
    if signature(old) == y:
        return "same"
    return "change"


def edit(a, b):
    return ratio(a.lower(), b.lower()) / 100


def decide(rule, change, hit, scores):
    """Produce just the instruction. A projection must be computed separately."""
    if change not in ("absent", "identical", "same", "change", "unresolved"):
        raise ValueError("Check prior status")
    if rule not in SCHEDULES:
        raise KeyError(rule)
    if rule == "fresh" or change == "absent":
        return "fresh"
    read = "project" if hit else "fresh"
    if rule == "typed":
        return read
    if rule == "identical":
        return "copy" if change == "identical" else "fresh"
    if rule == "copy":
        return "copy"
    if rule in THRESHOLDS:
        return "copy" if scores[rule] >= THRESHOLDS[rule] else read
    if rule == "fallback":
        return "project" if hit else "copy"
    if rule == "parsed":
        return "copy" if change == "unresolved" else read
    if change == "change":
        return "fresh" if rule == "without_facts" else read
    if rule == "uncertain" and change == "unresolved":
        return "copy" if scores["quora"] >= THRESHOLDS["quora"] else read
    return "copy"


@dataclass(frozen=True)
class Event:
    """The three alternatives can be precomputed for a quality-only comparison."""

    fresh: tuple
    projection: tuple | None
    change: str

    def choose(self, prior, policy, scores):
        action = decide(policy, self.change, self.projection is not None, scores)
        return action, {"copy": prior.reply, "project": self.projection, "fresh": self.fresh}[
            action
        ]


def best_cutoff(scores, correct, other, weight):
    """Hindsight single-threshold maximum, including tied values and all misses."""
    scores, correct, other, weight = (
        np.asarray(v, float) for v in (scores, correct, other, weight)
    )
    if (
        scores.ndim != 1
        or not scores.size
        or correct.shape != scores.shape
        or other.shape != scores.shape
        or weight.shape != scores.shape
        or not np.isfinite(np.stack([scores, correct, other, weight])).all()
        or (weight < 0).any()
        or weight.sum() <= 0
    ):
        raise ValueError("Missing or unusable pair")
    ix = np.argsort(-scores, kind="stable")
    sorted_scores = scores[ix]
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(ix) - 1]
    gains = ((correct - other) * weight)[ix].cumsum()[ends]
    base = np.dot(other, weight)
    k = int(np.argmax(gains))
    if gains[k] <= 0:
        return float(np.nextafter(sorted_scores[0], np.inf)), float(base / weight.sum())
    return float(sorted_scores[ends[k]]), float((base + gains[k]) / weight.sum())
