"""Independent application grading. Never imported by the selector or isolated reader."""

from dataclasses import dataclass

import numpy as np
from interpreter import answer
from stories import parse

from .attributes import typed
from .words import codes

BUDGETS = (48, 112, 224)


@dataclass
class Truth:
    facts: list
    questions: list
    slots: np.ndarray
    words: np.ndarray
    positions: np.ndarray
    denial: np.ndarray


def text_grid(slots):
    counts = np.r_[0, np.cumsum((slots != 0).sum(axis=1))]
    return slots[slots != 0], counts


def prepare(doc, head):
    data = doc.sentences()
    facts = [parse(s) for s in data]
    slots = codes(data, head)
    words, pos = text_grid(slots)
    return Truth(
        facts, doc.questions(), slots, words, pos, np.array([f.verb == "deny" for f in facts])
    )


def by_question(facts, truth):
    result = []
    for q in truth.questions:
        r = answer(facts, q.question, q.prefix)
        correct = bool(r.answer) and r.answer == q.answer
        if any(i < 0 or i >= q.prefix for i in r.evidence):
            raise ValueError("Invalid trace")
        verified = set(q.support) == set(r.evidence) and all(
            facts[i] == truth.facts[i] for i in r.evidence
        )
        result.append((correct, correct and verified, bool(r.answer)))
    return np.array(result, bool)


def suffixes(truth, slots):
    words, pos = text_grid(slots)
    prefix = np.array([q.prefix for q in truth.questions], int)
    a = truth.positions[prefix]
    b = pos[prefix]
    order = np.arange(1, max(BUDGETS) + 1)
    left = a[:, None] - order
    right = b[:, None] - order
    match = (
        (np.r_[truth.words, 0][np.maximum(-1, left)] == np.r_[words, 0][np.maximum(-1, right)])
        & (left >= 0)
        & (right >= 0)
    )
    for k in BUDGETS:
        count = match[:, :k].sum(axis=1)
        source_size = np.minimum(a, k)
        restored_size = np.minimum(b, k)
        exact = (count == source_size) & (count == restored_size)
        yield k, source_size, restored_size, count, exact


def evaluate(y, r, truth):
    facts = typed(r["fields"])
    same = np.array([f == t for f, t in zip(facts, truth.facts, strict=True)])
    denial = np.array([f.verb == "deny" for f in facts])
    slots = r["slots"]
    result = dict(
        n=len(facts),
        facts_correct=same.sum(),
        denied=truth.denial.sum(),
        denial_hits=(denial & truth.denial).sum(),
        denial_complete=(same & truth.denial).sum(),
        denial_add=(denial & ~truth.denial).sum(),
        clauses=(slots == truth.slots).all(axis=1).sum(),
        words=len(truth.words),
        unknown=(truth.slots < 0).sum(),
        occupied=((slots != 0) | (truth.slots != 0)).sum(),
        matched=((truth.slots == slots) & (slots > 0)).sum(),
        energy=np.sum(y * y),
        sse=np.sum((y - r["z"]) ** 2),
        questions=len(truth.questions),
    )
    final = by_question(facts, truth)
    for label, q in (
        ("full", final),
        ("early", by_question(typed(r["early"]), truth)),
        ("prefix", by_question(typed(r["prefix"]), truth)),
    ):
        result[label + "_correct"] = q[:, 0].sum()
        result[label + "_strict"] = q[:, 1].sum()
        result[label + "_answered"] = q[:, 2].sum()
        if label != "full":
            result[label + "_fixed"] = (~q[:, 0] & final[:, 0]).sum()
            result[label + "_lost"] = (q[:, 0] & ~final[:, 0]).sum()
            result[label + "_strict_fixed"] = (~q[:, 1] & final[:, 1]).sum()
            result[label + "_strict_lost"] = (q[:, 1] & ~final[:, 1]).sum()
    last = np.ones(len(final), bool)
    for k, a, b, count, exact in suffixes(truth, slots):
        stem = f"span{k}_"
        result[stem + "words"] = np.maximum(a, b).sum()
        result[stem + "matches"] = count.sum()
        result[stem + "eligible"] = (a == k).sum()
        result[stem + "exact"] = exact.sum()
        result[stem + "verified"] = (exact & final[:, 1]).sum()
        result[stem + "long_verified"] = (exact & final[:, 1] & (a == k)).sum()
        if np.any(exact & ~last):
            raise ArithmeticError("Non-nested suffix comparison")
        last = exact
    return result
