"""Learn references only on stacking questions. Article and edge models used here were fit earlier."""

import sys
from itertools import batched
from time import perf_counter

import numpy as np
import orjson

from src.fact_edges import dispatch, inputs, plans
from src.fact_history import Registry
from src.fact_labels import mask_question, match_triples, title_score
from src.two_reader import infer
from src.two_scoring import surface
from src.twowiki import separated

from .common import write
from .fact_data import WORK
from .fact_forms import forms
from .fact_history import REGISTRY
from .two_load import load
from .two_titles import december, get, selected, tasks, train

POLICIES = ("prior", "link", "transition", "stack", "separate", "marginal", "average")


def assignments(raw, q, key, frame):
    table = surface(q)
    titles = set(t for t, j in key)
    if len(titles) != frame.count or not set(frame.named) <= titles:
        return None
    if mask_question(q.question, titles)[1] != frame.named:
        return None
    users = sorted(titles - set(frame.named))
    if len(users) == 1:
        return users
    edges, _, _ = match_triples(table, key, raw["evidences"])
    scores = np.zeros((2, 2))
    for i, t in enumerate(frame.named):
        spans = edges.get((t, frame.left), [])
        for j, a, b in spans:
            tag = table[t][j][a:b]
            for k, u in enumerate(users):
                scores[i, k] = max(
                    scores[i, k], title_score(u, tag) + int(tag in " ".join(table[u][:2]))
                )
    if scores.trace() == scores[::-1].trace():
        return None
    return users if scores.trace() > scores[::-1].trace() else users[::-1]


def examples():
    mapper = forms()
    for x in december("train"):
        q, key = separated(x)
        if not selected(q, "stack"):
            continue
        choice = mapper.match(q.question, surface(q))
        if not choice.right:
            continue
        known = assignments(x, q, key, choice)
        if known:
            yield q, choice, known


def fit():
    start = perf_counter()
    history = Registry.load(REGISTRY)
    reader = load("dec", route="learned", policy="none", history=False)[0]
    x, y = [], []
    for i, batch in enumerate(batched(examples(), 128)):
        assignments = [inputs(q, frame, history) for q, frame, known in batch]
        for (f, _, _), v, (q, _, known) in zip(
            plans(reader, assignments), assignments, batch, strict=True
        ):
            table = tuple(surface(q))
            x.append(f)
            y.extend(int(table[j] == t) for t in known for j in v.path.rest)
        if i % 20 == 0:
            print("gather", len(x), len(y), round(perf_counter() - start, 3), flush=True)
    X = np.vstack(x)
    Y = np.array(y, "i")
    if not (len(X) == len(Y) and np.isfinite(X).all()):
        raise ArithmeticError("Check assignment labels")
    np.savez_compressed(WORK / "routes.npz", X=X, Y=Y)
    info = train(np.asfortranarray(X), Y, "property-route", 470, 6, 0.12, 945572)
    print(info, flush=True)
    write("fact_routes_fit", [info])


def route_batch(reader, mapper, history, linker, qs):
    frame = [mapper.match(q.question, surface(q)) for q in qs]
    result = [{} for q in qs]
    unknown = [i for i, f in enumerate(frame) if not f.count]
    ready = reader.propose([qs[i] for i in unknown], "all_edges")
    for p, i in zip(ready, unknown, strict=True):
        result[i] = dict.fromkeys(POLICIES, frozenset(p.titles))
    for i, target in enumerate(frame):
        if target.count and not target.right:
            result[i] = dict.fromkeys(POLICIES, frozenset(target.named))
    active = [i for i, f in enumerate(frame) if f.right]
    data = [inputs(qs[i], frame[i], history) for i in active]
    matrix = plans(reader, data)
    rate = infer(linker, [a for a, _, _ in matrix])
    for i, v, logits, (_, y, z) in zip(active, data, rate, matrix, strict=True):
        names = list(surface(qs[i]))
        for policy in POLICIES:
            ids = dispatch(v.path, logits, y, z, policy)
            result[i][policy] = frozenset(names[j] for j in ids)
    if any(len(tab) != len(POLICIES) for tab in result):
        raise ArithmeticError("Incomplete nomination")
    return frame, result


def assess(split):
    if split not in ("probe", "control"):
        raise ValueError("Check training split")
    mapper = forms()
    history = Registry.load(REGISTRY)
    reader = load("dec", route="learned", policy="none", history=False)[0]
    linker = get("property-route")
    bad = []
    rows = []
    for h, group in enumerate(batched(tasks(split, release="dec"), 128)):
        qs = [q for q, k in group]
        frames, out = route_batch(reader, mapper, history, linker, qs)
        base = reader.propose(qs, "all_edges")
        for f, chosen, p, (q, key) in zip(frames, out, base, group, strict=True):
            truth = {t for t, j in key}
            correct = {rule: int(s == truth) for rule, s in chosen.items()}
            rows.append(
                dict(
                    group="link" if f.right else "known" if f.count else "unknown",
                    size=len(truth),
                    original=int(set(p.titles) == truth),
                    **correct,
                )
            )
            if not correct["stack"]:
                bad.append((q.qid, q.question, sorted(truth), sorted(chosen["stack"])))
        if h % 20 == 0:
            print(h, len(rows), flush=True)
    (WORK / f"missed-{split}.json").write_bytes(orjson.dumps(bad))
    write(f"fact_{split}_title_examples", rows)
    summary = []
    for value in ("all", "link", "known", "unknown", 2, 4):
        subset = [r for r in rows if value in ("all", r["group"], r["size"])]
        for choice in ("original", *POLICIES):
            n = sum(r[choice] for r in subset)
            summary.append(
                dict(
                    group=value,
                    method=choice,
                    n=len(subset),
                    matched=n,
                    fail=len(subset) - n,
                    em=n / len(subset) if subset else "",
                )
            )
    write(f"fact_{split}_titles", summary)
    print(summary[:8], flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        fit() if job == "fit" else assess(job)
