"""Comparable full-sentence and cue-guarded display paths, including literal copying."""

from itertools import product

import numpy as np
from scipy.special import softmax

from .azalea_display import SOLVERS, decode, expose
from .guten import check
from .sycamore_fit import METHODS
from .sycamore_probe import KINDS, TAGS

MODES = ("sentences", "guard")
FILTERS = ("first", "legal", "direct", "mean", "warm")
FIT = {"_".join(map(str, k)): k for k in product(KINDS, METHODS, (65, 100), (0, 50))}
RAW = tuple(f"literal_{k}_{n}" for k, n in product(FILTERS, (1, 2))) + (
    "literal_stop",
    "literal_tempered",
)
ORDERS = tuple(FIT) + RAW
PLANS = tuple(f"{t}_{k}" for t, k in product(MODES, ORDERS))
NAMES = tuple(f"{key}__{solver}" for key, solver in product(PLANS, SOLVERS))
UNSEEN = "unprotected"
ACTIVE = ("field", "gentle")


def registered(chosen=None):
    if chosen is None:
        return NAMES
    check(chosen in NAMES and chosen.endswith("__coupled") and chosen.startswith("sentences_copy_"))
    return NAMES + (UNSEEN,)


def reading(book, mode, k, i, power=100):
    loc = book[mode + "_location"][i]
    value = softmax(loc * (power / 100.0))
    key = mode + "_" + k
    weight = (value[:, None] * book[key + "_mass"][i]).ravel()
    span = book[key + "_span"][i].reshape(-1, 2)
    check(abs(weight.sum() - 1) < 1.0e-9)
    return span, weight


def fitted(book, i, name):
    mode, k, power, blend = FIT[name]
    a, p = reading(book, mode, k, i, power)
    if blend:
        b, q = reading(book, "prior", "base", i)
        a = np.vstack((a, b))
        p = np.r_[p * (1 - blend / 100.0), q * (blend / 100.0)]
    return a, p


def top(span, p):
    check(len(span) == len(p) and (p >= 0).all() and abs(p.sum() - 1) < 1.0e-8)
    order = np.argsort(-p, kind="stable")[:256]
    return span[order], p[order] / p[order].sum()


def raw(probe, g, ptr):
    """The final fallback accounts for censored mass without converting it into a stop vote."""
    first = probe.sites
    pg = ptr.searchsorted(first, "right") - 1
    ends = ptr[pg + 1]
    sentences = g.sentence[first]
    bank = {}
    for k, n in product(FILTERS, (1, 2)):
        b = np.minimum(ends, g.bounds[np.minimum(sentences + n, len(g.bounds) - 1)])
        check((first < b).all())
        bank[f"literal_{k}_{n}"] = top(np.column_stack((first, b)), probe.pmf[:, TAGS.index(k)])
    trace = probe.trace
    check(len(trace) == 4)
    for k, t in zip(("literal_stop", "literal_tempered"), ("legal", "warm"), strict=True):
        j = first.searchsorted([r.origin for r in trace])
        p = probe.pmf[j, TAGS.index(t)]
        lists = []
        weights = []
        for r, v in zip(trace, p / p.sum(), strict=True):
            check(
                len(r.cuts) > 0 and (r.cuts > r.origin).all() and (r.mass[~r.measured] == 0).all()
            )
            w = r.mass.copy()
            w[-1] += r.residual
            lists.append(np.column_stack((np.full(len(r.cuts), r.origin), r.cuts)))
            weights.append(w * v)
        bank[k] = top(np.vstack(lists), np.concatenate(weights))
    check(tuple(bank) == RAW)
    return bank


def solve(guard, spans, p, scope):
    data = dict(
        direct_location=np.zeros((1, 1)),
        direct_exact_mass=p[None, None],
        direct_exact_span=spans[None, None],
    )
    return expose(guard, data, 0, "direct_exact_100_0", scope)


def create(guard, ptr, book, probes, chosen=None, count=30):
    names = registered(chosen)
    shape = (count, len(names), 3)
    coords = []
    pieces = np.zeros(shape, "i2")
    gains = np.zeros(shape, "i8")
    proof = []
    expected = []
    for i in range(count):
        direct = raw(probes[i], guard, ptr)
        inputs = {k: fitted(book, i, k) for k in FIT}
        inputs.update(direct)
        j = 0
        for plan in (*PLANS, *((UNSEEN,) if chosen else ())):
            tagged = chosen.split("__")[0] if plan == UNSEEN else plan
            scope, name = tagged.split("_", 1)
            use = scope if plan != UNSEEN else UNSEEN
            choices, cert = solve(guard, *inputs[name], use)
            proof.append(cert)
            for tag in SOLVERS if plan != UNSEEN else ("coupled",):
                check(names[j] == (plan + "__" + tag if plan != UNSEEN else UNSEEN))
                path, gains[i, j] = choices[tag]
                for h, runs in enumerate(path):
                    pieces[i, j, h] = len(runs)
                    coords.extend(runs)
                    expected.append(runs)
                j += 1
        check(j == len(names))
    out = dict(
        names=np.asarray(names),
        pieces=pieces,
        coords=np.asarray(coords, "i").reshape(-1, 2),
        gain=gains,
        proof=np.array(proof, "i8").reshape(count, -1, 9),
    )
    if count == 30:
        check(expected == [a for *_, path in decode(out, names) for a in path])
    return out
