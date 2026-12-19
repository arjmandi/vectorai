"""Bind a decoded request to a literal quote, a comparison, or a fresh read."""

from dataclasses import replace

from .fact_live import nominate, prior
from .fact_read import Request
from .follow import recall, views
from .follow_live import fresh
from .intent import resolve


def compile_all(reader, questions):
    return [resolve(q.question, views(q), reader.router.forms, reader.registry) for q in questions]


def mode(program):
    # If a learned, affirmative comparison has an exact parse, retain the native
    # output. Generalization to a new operation uses the explicit comparator.
    if program.source == "known" and program.operation in (
        "more",
        "same",
        "earlier",
        "later",
        "longer",
    ):
        return replace(program, operation="unknown")
    return program


def lookup(reader, q, d, previous, policy="reuse"):
    if policy == "fresh":
        return None
    if policy not in ("reuse", "single", "same"):
        raise ValueError("Check prior privileges")
    if policy == "same":
        from .follow import version

        return (
            previous.reply
            if previous.source == version(q) and q.question == previous.question
            else None
        )
    return recall(q, d, previous, reader.dictionary, reader.registry, leaf_only=policy == "single")


def query(reader, questions, programs, stored=None, policy="fresh"):
    output = [None] * len(questions)
    if stored is not None:
        output = [
            lookup(reader, q, d, p, policy)
            for q, d, p in zip(questions, programs, stored, strict=True)
        ]
    elif policy != "fresh":
        raise ValueError("Reusing an unpaid reply")
    if len(questions) != len(programs):
        raise ValueError("Check programs")
    hit = [item is not None for item in output]
    missing = [i for i, t in enumerate(hit) if not t]
    if missing:
        jobs = [questions[i] for i in missing]
        tasks = [mode(programs[i]) for i in missing]
        opened = fresh(reader, jobs, tasks)[0]
        for j, v in zip(missing, opened, strict=True):
            output[j] = v
    return output, hit


def alternative(reader, q, d):
    """Does a trained two-hop rule for the same surface question offer an indirect proof?"""
    if not d.leaf:
        return False, False
    old = reader.router.forms.match(q.question, views(q))
    if not (old.count == 2 and old.right and len(old.named) == 1 and old.named == d.frame.named):
        return False, False
    (a,) = Request.from_question(nominate(q, d.frame.named), d.frame)
    known = prior(a, reader.registry)
    return True, not known
