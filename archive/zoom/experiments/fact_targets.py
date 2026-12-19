"""Learn from prior roles, locations and outcomes. Only the stack training split is opened."""

import sys
from time import perf_counter

import numpy as np

from src.fact_decide import Evidence
from src.fact_history import Registry
from src.fact_labels import match_triples
from src.fact_offer import proposal
from src.fact_queries import Frame
from src.two_scoring import surface
from src.twowiki import rows, separated

from .common import write
from .fact_data import WORK
from .fact_downstream import prepare
from .fact_history import REGISTRY
from .fact_roster import panel, stream
from .fact_stack import lexicon
from .two_titles import december, get, selected, train

CHEAP = "flow64-4"
DEEP = "span-3"


def exact(part, quote, target):
    if quote is None:
        return 0
    return int(quote[:3] in target.get((part.name, part.role), ()))


def references(release):
    source = {"apr": rows, "dec": december}[release]
    for raw in source("train"):
        q, key = separated(raw)
        if selected(q, "stack"):
            yield q, key, raw["evidences"]


def data(release, trial=False):
    """No alias expansion. Only phrases aligned with the actual labeled lines count."""
    name = release + "_stack"
    start = perf_counter()
    terms = lexicon()
    models = prepare(name, CHEAP, [DEEP] if not trial else [])
    registry = Registry.load(REGISTRY)
    features = []
    outcomes = []
    is_known = []
    costs = []
    assigned = 0
    n = 0
    for (q, key, triples), (ident, spec, chosen) in zip(
        references(release), stream(name, "reads"), strict=True
    ):
        if q.qid != ident or set(chosen["given"]) != {t for t, j in key}:
            raise ArithmeticError("Inconsistent training rows")
        p = panel(q, chosen["given"])
        spec["named"] = tuple(spec["named"])
        f = Frame(**spec)
        citations = match_triples(surface(q), key, triples)[0]
        record = Evidence.create(p, f, registry, models)
        initial = record.peak(CHEAP)
        advanced = record.peak(DEEP) if not trial else initial
        for a, v, prior, c, d in zip(
            record.parts, record.locations[CHEAP], record.store, initial, advanced, strict=True
        ):
            info = proposal(v, prior, registry, terms)
            features.append(info.features)
            assigned += int((a.name, a.role) in citations)
            x = exact(a, c, citations)
            y = exact(a, d, citations)
            outcomes.append((x, int(y and not x), int(x and not y)))
            is_known.append(info.known)
            costs.append(info.price)
            if info.known and c != d:
                raise ArithmeticError("Frozen facts changed")
        n += 1
        if n % 5000 == 0:
            print(n, len(costs), assigned, round(perf_counter() - start, 3), flush=True)
        if trial and n >= 256:
            break
    X = np.asarray(features, "f")
    Y = np.asarray(outcomes, "i")
    known = np.asarray(is_known)
    cost = np.asarray(costs)
    if not np.isfinite(X).all() or X.shape != (len(cost), 48):
        raise ValueError(f"Check gate features: {X.shape}")
    info = dict(
        release=release,
        q=n,
        slots=len(cost),
        assigned=assigned,
        observed=int(known.sum()),
        initial=int(Y[:, 0].sum()),
        help=int(Y[:, 1].sum()),
        hurt=int(Y[:, 2].sum()),
        tokens=int(cost.sum()),
        open_tokens=int(cost[~known].sum()),
        seconds=perf_counter() - start,
    )
    print(info, flush=True)
    if not trial:
        np.savez_compressed(WORK / f"gate-{release}.npz", X=X, Y=Y, known=known, cost=cost)
        write(f"fact_{release}_gate_training", [info])


def gate(release, label):
    return f"offers-{release}-{label}"


RESPONSES = ("right", "repair", "lose")


def load(release):
    return [get(gate(release, k)) for k in RESPONSES]


def fit(release):
    with np.load(WORK / f"gate-{release}.npz") as f:
        X = np.asfortranarray(f["X"])
        Y = f["Y"]
        known = f["known"]
    stats = []
    for i, k in enumerate(RESPONSES):
        mask = (~known) | (i == 0)
        a = train(np.asfortranarray(X[mask]), Y[mask, i], gate(release, k), 170, 4, 0.075, 4352)
        stats.append(a)
    write(f"fact_{release}_gate_fit", stats)


if __name__ == "__main__":
    for job in sys.argv[2:]:
        data(job, sys.argv[1] == "pilot")
        if sys.argv[1] == "fit":
            fit(job)
