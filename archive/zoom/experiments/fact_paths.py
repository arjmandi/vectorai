"""Check fast nominations against the ungated graph before selecting conditional readers."""

import sys
from collections import Counter
from time import perf_counter

from src.fact_history import Registry
from src.fact_route import choices
from src.two_scoring import surface

from .common import write
from .fact_history import REGISTRY
from .fact_roster import checked


def compare(name):
    if name.split("_")[1] not in ("probe", "control"):
        raise ValueError("Check partition")
    history = Registry.load(REGISTRY)
    totals = {}
    tic = perf_counter()
    for q, key, f, options in checked(name):
        table = surface(q)
        truth = frozenset(t for t, j in key)
        full = frozenset(options["average"])
        for method, value in choices(f, table, history).items():
            if method not in totals:
                totals[method] = Counter()
            done = bool(value)
            selected = frozenset(value) if done else full
            totals[method].update(
                queries=1,
                backup=int(not done),
                failed=int(selected != truth),
                helped=int(selected == truth and truth != full),
                hurt=int(selected != truth and truth == full),
                different=int(selected != full),
                missing=int(not any(set(v) == selected for v in options.values())),
                approved=int(done),
                wrong_fast=int(done and selected != truth),
            )
    out = []
    for method, vals in totals.items():
        out.append(dict(name=name, method=method, **vals, em=1 - vals["failed"] / vals["queries"]))
        print(out[-1], flush=True)
    write(f"fact_{name}_paths", out)
    print("seconds", perf_counter() - tic, flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        compare(job)
