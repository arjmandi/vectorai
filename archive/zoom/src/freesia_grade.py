"""Aggregate generated replies by book without releasing source or answer text."""

from collections import Counter

import numpy as np

from experiments.common import tokens

from .azalea_scope import contains, marker
from .freesia import parts
from .guten import WIDTHS, check

METRICS = (
    "n",
    "support",
    "f1",
    "em",
    "capped",
    "blank",
    "length",
    "words",
    "pieces",
    "missing",
    "absent",
    "any_missing",
    "any_absent",
    "polarity",
    "input_tokens",
    "output_tokens",
    "hit_f1",
    "miss_f1",
    "hit_em",
    "miss_em",
    "over512",
    "hit_blank",
    "miss_blank",
)
CHANGES = (
    "n",
    "gain",
    "loss",
    "tie",
    "same",
    "same_normalized",
    "cue_lost",
    "cue_added",
    "before_f1",
    "after_f1",
    "before_em",
    "after_em",
    "retained",
)
PATH = (
    "n",
    "drop",
    "both_drop",
    "improve",
    "always_supported",
    "ever_supported",
    "first_lost",
    "nested",
    "all_equal",
    "all_equal_normalized",
    "all_exact",
    "any_exact",
    "any_polarity_change",
    "support_gain_f1_drop",
    "no_support_gain_f1_up",
)
PAIRS = ("00", "01", "10", "11")
FIELDS = ("views", "transitions", "paths")


def grade(q, v, t, bits, capped, hit, inlen, outlen):
    p = tokens(v)
    ref = tokens(t)
    observed = set(tokens(" ".join(bits)))
    both = observed.union(tokens(q))
    missing = sum(x not in observed for x in p)
    absent = sum(x not in both for x in p)
    check(absent <= missing)
    polarity = int(any(marker(x) for x in v.split()))
    em = int(bool(p) and p == ref)
    f1 = 2 * sum((Counter(p) & Counter(ref)).values()) / (len(p) + len(ref)) if p and ref else 0.0
    check(em == int(f1 == 1 and p == ref))
    return dict(
        n=1,
        support=hit,
        f1=f1,
        em=em,
        capped=int(capped),
        blank=int(not p),
        length=len(p),
        words=sum(len(b.split()) for b in bits),
        pieces=len(bits),
        missing=missing,
        absent=absent,
        any_missing=int(bool(missing)),
        any_absent=int(bool(absent)),
        polarity=polarity,
        input_tokens=inlen,
        output_tokens=outlen,
        hit_f1=hit * f1,
        miss_f1=(1 - hit) * f1,
        hit_em=hit * em,
        miss_em=(1 - hit) * em,
        over512=int(inlen > 512),
        hit_blank=hit * int(not p),
        miss_blank=(1 - hit) * int(not p),
    )


def transition(before, after, v, u, kept):
    x, y = before["f1"], after["f1"]
    a, b = before["polarity"], after["polarity"]
    return dict(
        n=1,
        gain=int(x < y),
        loss=int(x > y),
        tie=int(x == y),
        same=int(v == u),
        same_normalized=int(tokens(v) == tokens(u)),
        cue_lost=int(a > b),
        cue_added=int(a < b),
        before_f1=x,
        after_f1=y,
        before_em=before["em"],
        after_em=after["em"],
        retained=int(kept),
    )


def trace(v, view, retained):
    check(len(v) == len(view) == 3 and len(retained) == 2)
    order = [w["f1"] for w in view]
    fall = [order[j] < order[j - 1] for j in (1, 2)]
    up = [order[j] > order[j - 1] for j in (1, 2)]
    hits = [w["support"] for w in view]
    em = [w["em"] for w in view]
    cue = [w["polarity"] for w in view]
    return dict(
        n=1,
        drop=int(any(fall)),
        both_drop=int(all(fall)),
        improve=int(any(up)),
        always_supported=int(all(hits)),
        ever_supported=int(any(hits)),
        first_lost=int(hits[0] and not all(hits)),
        nested=int(all(retained)),
        all_equal=int(len(set(v)) == 1),
        all_equal_normalized=int(len(set(tuple(tokens(s)) for s in v)) == 1),
        all_exact=int(all(em)),
        any_exact=int(any(em)),
        any_polarity_change=int(len(set(cue)) > 1),
        support_gain_f1_drop=int(any(hits[j + 1] > hits[j] and fall[j] for j in range(2))),
        no_support_gain_f1_up=int(any(hits[j + 1] <= hits[j] and up[j] for j in range(2))),
    )


def vector(r, keys):
    check(tuple(r) == keys)
    return list(r.values())


def inspect(shelf, marks, spans, questions, refs, record, names, runs, decoded, original):
    count = len(names)
    check(len(refs) == len(questions) == 30 and len(set(names)) == count)
    check(original.shape == (30, count - 2, 3) and np.array_equal(record["names"], names))
    view = np.zeros((count, 3, len(METRICS)))
    transitions = np.zeros((count, 2, 4, len(CHANGES)))
    paths = np.zeros((count, len(PATH)), "i")
    for i, question in enumerate(questions):
        lookup = {}
        for j, key in enumerate(names):
            current = []
            answers = []
            for h, path in enumerate(runs[i, j]):
                slot = record["lookup"][i, j, h]
                check(i == record["question"][slot])
                v = decoded[slot]
                if path not in lookup:
                    quoted = parts(shelf, path, WIDTHS[h])
                    hit = int(
                        bool(marks[i].target and any(marks[i].target in b.lower() for b in quoted))
                    )
                    check(hit == int(any(a <= x < y <= b for a, b in path for x, y, _ in spans[i])))
                    lookup[path] = (
                        slot,
                        grade(
                            question,
                            v,
                            refs[i],
                            quoted,
                            record["capped"][slot],
                            hit,
                            int(record["inlen"][slot]),
                            int(record["outlen"][slot]),
                        ),
                    )
                inp, r = lookup[path]
                check(
                    inp == slot
                    and r["words"] == record["size"][i, j, h]
                    and r["pieces"] == record["pieces"][i, j, h]
                    and r["words"] <= WIDTHS[h]
                )
                if j < count - 2:
                    check(original[i, j, h] == r["support"])
                view[j, h] += vector(r, METRICS)
                answers.append(v)
                current.append(r)
            keep = []
            for h in range(2):
                kept = contains(runs[i, j, h + 1], runs[i, j, h])
                keep.append(kept)
                before, after = current[h : h + 2]
                check(not kept or before["support"] <= after["support"])
                z = 2 * before["support"] + after["support"]
                observed = transition(before, after, *answers[h : h + 2], kept)
                transitions[j, h, z] += vector(observed, CHANGES)
            paths[j] += vector(trace(answers, current, keep), PATH)
            if not key.endswith("__independent"):
                check(all(keep))
    validate(view, transitions, paths)
    return view, transitions, paths


def validate(view, transitions, paths):
    a = {k: view[..., i] for i, k in enumerate(METRICS)}
    b = {k: transitions[..., i] for i, k in enumerate(CHANGES)}
    c = {k: paths[..., i] for i, k in enumerate(PATH)}
    for x in view, transitions, paths:
        check(np.isfinite(x).all() and (x >= 0).all())
    check((a["n"] == 30).all() and (b["n"].sum(-1) == 30).all() and (c["n"] == 30).all())
    check(np.array_equal(a["support"][..., :2], b["n"][..., 2:].sum(-1)))
    check(np.array_equal(a["support"][..., 1:], b["n"][..., 1::2].sum(-1)))
    check(np.array_equal(b["n"], b["gain"] + b["loss"] + b["tie"]))
    check((a["em"] <= a["f1"]).all() and (a["f1"] <= 30).all())
    check((a["absent"] <= a["missing"]).all() and (a["missing"] <= a["length"]).all())
    check(np.allclose(a["hit_f1"] + a["miss_f1"], a["f1"]))
    check(np.allclose(b["before_f1"].sum(-1), a["f1"][..., :2]))
    check(np.allclose(b["after_f1"].sum(-1), a["f1"][..., 1:]))
    check(np.array_equal(b["loss"].sum((-2, -1)), c["drop"] + c["both_drop"]))
    check((b["same_normalized"] >= b["same"]).all())
    check((b["tie"] >= b["same_normalized"]).all())
    check((c["all_equal_normalized"] >= c["all_equal"]).all())
