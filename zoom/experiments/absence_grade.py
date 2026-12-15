"""Lock one-fold decisions without reading test labels, then grade every test line."""

import csv
import hashlib
import sys
from dataclasses import asdict, dataclass

import numpy as np

from src.absence import clean, flags, measure, ordered
from src.absence_decision import GAP, MASS, MAX, PEAK, tune
from src.absence_model import HALTS
from src.data import RESULTS
from src.two_scoring import components

from .absence_data import entries
from .absence_fit import OBJECTIVES
from .absence_offer import load
from .common import write


@dataclass(frozen=True)
class Decision:
    method: str
    writer: str
    many: bool
    key: str
    cut: float


def readers(mode):
    if mode == "closed":
        return [
            "previous",
            *(r + "_" + loss for loss in OBJECTIVES for r in ("flow", "local")),
            "roberta",
        ]
    return ["frozen", "roberta", *HALTS, "basis_flow", "basis_local", "basis_joint"]


def choose(mode):
    panel = "select" if mode == "closed" else "dev"
    examples = list(entries(mode, panel))
    results = []
    for rule in readers(mode):
        rows = load(mode, panel, rule)
        enabled = rule not in ("previous", "frozen", "roberta", "ends") and not rule.endswith(
            ("_ends", "_one")
        )

        def test(multi, metric=PEAK, name=rule, items=rows, writer=rule):
            cut, score = tune(examples, items, multi, metric)
            return Decision(name, writer, multi, metric, cut), score

        choice, score = test(enabled)
        options = [(choice, score)]
        if rule == "previous":
            candidates = [test(False, tag, rule + "_" + tag) for tag in (PEAK, GAP, MASS)]
            chosen, best = max(candidates, key=lambda v: v[1])
            options = [
                (Decision(rule, rule, False, PEAK, -2 * MAX), None),
                (Decision(rule + "_tuned", rule, False, chosen.key, chosen.cut), best),
                *candidates,
            ]
        else:
            options.append((Decision(rule + "_zero", rule, enabled, PEAK, 0.0), None))
            if enabled:
                options.append(test(False, PEAK, rule + "_single"))
        results.extend(
            dict(mode=mode, split=panel, n=len(examples), **asdict(d), tuned_f1=f)
            for d, f in options
        )
    write(f"absence_{mode}_decision", results)


def decisions(mode):
    with (RESULTS / f"absence_{mode}_decision.csv").open() as f:
        return {
            r["method"]: Decision(
                r["method"], r["writer"], r["many"] == "True", r["key"], float(r["cut"])
            )
            for r in csv.DictReader(f)
        }


def groups(examples):
    src = {}
    natural = {}
    seen = set()
    unique = []
    by_subject = []
    attributes = []
    for i, x in enumerate(examples):
        new = x.request() not in seen
        unique.append(new)
        seen.add(x.request())
        t = clean(x.title)
        by_subject.append(t)
        attributes.append((("a." + t, 0), ("b." + clean(x.text), 0)))
        src.setdefault(x.relation, []).append(i)
    for k, v in src.items():
        natural["relation/" + k] = np.asarray(v, dtype=np.int32)
    return (
        {
            "all": np.arange(len(examples)),
            "distinct": np.flatnonzero(unique),
            "one_value": np.flatnonzero([len(x.answers) == 1 for x in examples]),
            "multiple_values": np.flatnonzero([len(x.answers) > 1 for x in examples]),
            **natural,
        },
        np.asarray(components(attributes), "i"),
        by_subject,
    )


def reply_stats(item, quote, guess, label, cut, many):
    active = guess.score(label) > cut
    p = quote if active else ""
    spans = guess.spans(many) if active else ()
    if any(not (0 <= a < b <= len(item.text)) for a, b in spans) or any(
        b > u for (_a, b), (u, _v) in zip(spans, spans[1:], strict=False)
    ):
        raise ArithmeticError("Untraceable answer")
    if p != " ".join(item.text[a:b] for a, b in spans):
        raise ArithmeticError("Text does not match quotation")
    return (
        *flags(item.answers, p),
        int(ordered(item.answers, p)),
        int(bool(p)),
        len(spans),
        len(p),
    )


def summary(arr):
    n = len(arr)
    tp, tn, p, a, strict, raw, spans, chars = map(int, arr.sum(0))
    return dict(
        n=n,
        **measure(tp, tn, p, a, n),
        strict=strict / n,
        raw_return=raw,
        spans=spans,
        chars=chars,
        silent_on_positive=a - (p - ((n - a) - tn)),
    )


def grades(mode, save=True):
    examples = list(entries(mode, "test"))
    ids, clusters, subjects = groups(examples)
    roles = [x.relation for x in examples]
    choices = decisions(mode)
    totals = []
    arrays = {}
    for rule in readers(mode):
        offers = load(mode, "test", rule)
        if len(offers) != len(examples):
            raise ValueError("Prediction length mismatch")
        quotes = {
            s: [v.quote(x.text, s) for x, v in zip(examples, offers, strict=True)]
            for s in (False, True)
        }
        for name, c in choices.items():
            if c.writer != rule:
                continue
            answers = quotes[c.many]
            flags_ = np.asarray(
                [
                    reply_stats(x, p, v, c.key, c.cut, c.many)
                    for x, p, v in zip(examples, answers, offers, strict=True)
                ],
                "i",
            )
            arrays[name] = flags_[:, :6].astype("B")
            for region, idx in ids.items():
                if not len(idx):
                    continue
                totals.append(dict(mode=mode, method=name, group=region, **summary(flags_[idx])))
    if set(arrays) != choices.keys():
        raise ValueError("Unscored prediction")
    if save:
        write(f"absence_{mode}_grade", totals)
        aux = dict(
            role=np.asarray(roles),
            subject=np.array([hashlib.sha256(t.encode()).digest() for t in subjects], dtype="V32"),
            cluster=clusters,
            unique=ids["distinct"],
        )
        np.savez_compressed(RESULTS / f"absence_{mode}_paired.npz", **aux, **arrays)
    for row in totals:
        if row["group"] == "all" and row["method"] in readers(mode):
            print(
                mode,
                row["method"],
                row["n"],
                *[
                    round(row[k] * 100, 3)
                    for k in ("precision", "recall", "f1", "tnr", "em", "strict")
                ],
                flush=True,
            )


def combine():
    values = {}
    for k in range(10):
        with (RESULTS / f"absence_{k}_grade.csv").open() as f:
            for t in csv.DictReader(f):
                if t["group"] in ("all", "distinct", "multiple_values", "one_value"):
                    label = t["group"], t["method"]
                    values.setdefault(label, []).append(t)
    scores = []
    for (group, name), items in values.items():
        if len(items) != 10:
            raise ValueError("Missing fold")
        fields = [
            "n",
            "failures",
            "returned",
            "positives",
            "correct",
            "withheld",
            "negatives",
            "raw_return",
            "spans",
            "chars",
            "silent_on_positive",
        ]
        summed = {key: sum(int(r[key]) for r in items) for key in fields}
        mean = {
            key: float(np.mean([float(r[key]) for r in items]))
            for key in ("precision", "recall", "f1", "tnr", "em", "strict")
        }
        scores.append(dict(group=group, method=name, **mean, **summed))
        if group == "all":
            print(
                name,
                summed["n"],
                *[round(100 * mean[k], 3) for k in ("precision", "recall", "f1", "tnr", "em")],
            )
    write("absence_open_grade", scores)


if __name__ == "__main__":
    if sys.argv[1] == "combine":
        combine()
    else:
        for target in sys.argv[2:]:
            mode = target if target == "closed" else int(target)
            (choose if sys.argv[1] == "choose" else grades)(mode)
