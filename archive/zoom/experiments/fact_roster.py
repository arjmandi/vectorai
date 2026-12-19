"""Request a sparse slice of a full 34-property writer for retrospective evaluation.

Held-out rows are transformed using the question and its hash-ordered tables alone.
Only stacking training examples use known supporting titles, to train a conditional readout.
"""

import sys
from collections import Counter
from dataclasses import asdict
from io import BufferedReader
from itertools import batched
from time import perf_counter

import orjson
import zstandard as zstd

from src.fact_codec import RELATIONS
from src.fact_history import Registry
from src.fact_queries import Frame
from src.fact_route import choices as direct
from src.two_reader import Panel
from src.two_roles import source_key
from src.two_scoring import surface
from src.two_titles import collapse

from .common import write
from .fact_data import WORK
from .fact_edges import route_batch
from .fact_forms import forms
from .fact_history import REGISTRY
from .two_load import load
from .two_titles import get, tasks


def stored(name, field, alt=""):
    return WORK / f"{name}-{field}{alt}.jsonl.zst"


def stream(name, field, alt=""):
    with BufferedReader(zstd.open(stored(name, field, alt), "rb")) as z:
        for line in z:
            yield orjson.loads(line)


def nominations(name, limit=None):
    release, use = name.split("_")
    if use not in ("probe", "control", "dev", "stack"):
        raise ValueError("Check use")
    mapper = forms()
    if use != "stack":
        reader = load(release, route="learned", policy="none", history=False)[0]
        history = Registry.load(REGISTRY)
        linker = get("property-route")
    for group in batched(tasks(use, limit, release), 128):
        qs = [q for q, _ in group]
        if use == "stack":
            for q, key in group:
                yield q, mapper.match(q.question, surface(q)), {"given": {t for t, _ in key}}
            continue
        frames, choices = route_batch(reader, mapper, history, linker, qs)
        if use in ("dev", "control"):
            for f, q, d in zip(frames, qs, choices, strict=True):
                direct_paths = direct(f, surface(q), history)
                for policy in ("observe", "alias", "cautious"):
                    d["shortcut_" + policy] = direct_paths[policy] or d["average"]
        for method in ("learned", "all_edges", "quick"):
            for p, d in zip(reader.propose(qs, method), choices, strict=True):
                d[method] = frozenset(p.titles)
        yield from zip(qs, frames, choices, strict=True)


def panel(q, choice):
    r = Panel(q, *collapse(q))
    r.nominate([i for i, t in enumerate(r.names) if t in choice])
    if set(r.titles) != set(choice):
        raise KeyError("Unknown source")
    return r


def checked(name, route=None, limit=None):
    release, use = name.split("_")
    for (q, key), (h, spec, raw) in zip(
        tasks(use, limit, release), stream(name, "reads"), strict=True
    ):
        if h != q.qid:
            raise ValueError("Inconsistent row order")
        spec["named"] = tuple(spec["named"])
        f = Frame(**spec)
        if route is None:
            yield q, key, f, raw
        else:
            yield panel(q, raw[route]), key, f


def add(store, t, lines, role):
    h = source_key(t, lines)
    if h not in store:
        store[h] = (t, lines, set())
    title, text, roles = store[h]
    if (t, lines) != (title, text):
        raise ValueError("Source collision")
    roles.add(RELATIONS.index(role))
    return h


def roster(name, limit=None):
    start = perf_counter()
    store = {}
    counts = Counter()
    channel_use = Counter()
    with zstd.open(stored(name, "reads"), "wb") as save:
        for q, frame, selected in nominations(name, limit):
            table = surface(q)
            routes = {u: [t for t in table if t in names] for u, names in selected.items()}
            options = {tuple(t) for t in routes.values()}
            counts.update(queries=1, unique_choices=len(options), parsed=int(frame.count > 0))
            main = tuple(routes["given" if "given" in routes else "average"])
            for titles in sorted(options):
                for t, r in zip(titles, frame.channels(q.question, titles), strict=True):
                    h = add(store, t, table[t], r)
                    if main == titles:
                        channel_use[h, r] += 1
            save.write(orjson.dumps((q.qid, asdict(frame), routes)) + b"\n")
            if counts["queries"] % 2000 == 0:
                print(
                    name,
                    counts["queries"],
                    len(store),
                    round(perf_counter() - start, 2),
                    flush=True,
                )
    order = sorted(store)
    with zstd.open(stored(name, "sources"), "wb") as z:
        for h in order:
            t, lines, ids = store[h]
            z.write(orjson.dumps((h, t, lines, sorted(ids))) + b"\n")
    primary = {k for k, r in channel_use}
    record = dict(
        name=name,
        **counts,
        requests=channel_use.total(),
        primary_articles=len(primary),
        primary_fields=len(channel_use),
        repeats=sum(x > 1 for x in channel_use.values()),
        articles=len(order),
        fields=sum(len(f) for t, lines, f in store.values()),
        seconds=perf_counter() - start,
    )
    write(f"fact_{name}_roster", [record])
    print(record, flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        roster(job)
