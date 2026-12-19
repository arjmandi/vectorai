"""Training-only trials. Return quotations independently of all references."""

import sys
from time import perf_counter

import orjson
import zstandard as zstd

from src.fact_answer import Dictionary, Plan, compare, statements
from src.fact_history import Registry
from src.fact_read import Location, Request

from .fact_aliases import TRAIN_NAMES
from .fact_encode import replay
from .fact_evaluate import summarize
from .fact_history import REGISTRY
from .fact_roster import checked, stored


def record(output, parts, quotes, picked, values, rule, stat=None):
    if picked is None:
        picked = tuple(
            (a.name, slot[0] if slot else 0) for a, slot in zip(parts, quotes, strict=True)
        )
    addresses = tuple((a.name, *slot) for a, slot in zip(parts, quotes, strict=True) if slot)
    pay = dict(
        active=int(stat is not None),
        visits=stat.visited if stat else 0,
        candidates=stat.total if stat else 0,
        rounds=stat.rounds if stat else 0,
        exposed=stat.exposed if stat else 0.0,
    )
    return output, addresses, sorted(picked), statements(parts, quotes, values), rule, pay


def memories(parts, history):
    result = []
    for a in parts:
        known = a.facts(history)
        if known:
            j, x, y = known[0]
            result.append((j, x, y, a.lines[j][x:y]))
        else:
            result.append(None)
    return tuple(result)


def sampled(p, frame, field, history, values, extended=False):
    parts = Request.from_question(p, frame)
    initial = [Location.fetch(field, a) for a in parts]
    known = memories(parts, history)
    trial = {}
    first = tuple(v.top("peak") for v in initial)
    supplied = tuple(h or v for h, v in zip(known, first, strict=True))
    for label in ("peak", "joint", "starts", "free", "remember", "anchored"):
        if label == "remember":
            quotes = supplied
        elif label == "anchored":
            quotes = tuple(h or v.top() for h, v in zip(known, initial, strict=True))
        else:
            quotes = tuple(v.top(label) for v in initial)
        plan = Plan.resolve(
            frame, parts, quotes, history if label in ("remember", "anchored") else None
        )
        out = plan.apply(parts, quotes, values)
        trial[label] = record(out, parts, quotes, None, values, plan.rule)
    more = [("integrate", None, first, 1.0, 30), ("reference", known, supplied, 1.0, 30)]
    if extended:
        more += [
            ("smooth", None, first, 1.4, 30),
            ("sharp", None, first, 0.7, 30),
            ("compact", None, first, 1.0, 7),
            ("formal", None, first, 1.0, 512),
        ]
    for label, fixed, quotes, temp, width in more:
        plan = Plan.resolve(frame, parts, quotes, history if fixed else None)
        out, info, tape = compare(field, parts, quotes, plan, values, fixed, width, temp)
        trial[label] = record(out, parts, tape, None, values, plan.rule, info)
    return trial


def attempt(name, model, extended=False):
    if name.split("_")[1] != "probe":
        raise ValueError("For testing use only the probe partition")
    label = model.replace("-", "_") + "_sample" + ("_range" if extended else "")
    start = perf_counter()
    field = replay(name, model)
    registry = Registry.load(REGISTRY)
    dictionary = Dictionary.load(TRAIN_NAMES)
    with zstd.open(stored(name, label), "wb") as file:
        for i, (p, _, frame) in enumerate(checked(name, "average")):
            outcomes = sampled(p, frame, field, registry, dictionary, extended)
            file.write(orjson.dumps((p.row.qid, outcomes)) + b"\n")
            if i % 1000 == 0:
                print(name, model, i, round(perf_counter() - start, 3), flush=True)
    summarize(name, label)


if __name__ == "__main__":
    for job in sys.argv[2:]:
        attempt(job, sys.argv[1].removeprefix("wide-"), sys.argv[1].startswith("wide-"))
