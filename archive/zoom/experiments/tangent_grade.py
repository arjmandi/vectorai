"""Attention errors, whole-question effects and a downstream source-address check."""

import argparse
import time

import numpy as np

from src.data import RESULTS, ROOT
from src.edge_data import digest
from src.tangent import response
from src.tangent_choice import RULES
from src.tangent_data import (
    BOOKS,
    DIMS,
    FOLDER,
    HEADS,
    PREVIOUS,
    SIZES,
    STRENGTH,
    head,
    labels,
    load,
    original,
    pool,
    prior,
    projection,
    questions,
)
from src.tangent_metrics import (
    contributions,
    draws,
    paired,
    parts,
    predict_many,
    ranking,
    retrieval,
    total,
)

from .common import write


def readers(book, h):
    mem = {}
    for t in SIZES:
        group = load(FOLDER / f"{book}-{h:02}-{t}.npz")
        if tuple(group) != RULES:
            raise ArithmeticError("Unexpected reader registry")
        for rule, m in group.items():
            mem[f"{rule}{t}"] = m
    mem["prior512"] = prior(book, h)
    mem.update(load(FOLDER / "pins" / f"{book}-{h:02}.npz"))
    return mem


def panels(x, owner):
    """x has shape questions by four comparisons by seven additive measures."""
    views = dict(
        alice=x[:, 0],
        oz=x[:, 1],
        absolute=x[:, 0] + x[:, 1],
        paired=x[:, 2],
        mixture=x[:, 3],
        own=x[np.arange(len(x)), (owner == "oz").astype(int)],
    )
    for i, b in enumerate(BOOKS):
        views[f"{b}_own"] = x[owner == b, i]
    return views


def grade_questions(names, sums, owner):
    table, pairs = [], []
    boot = draws(len(owner))
    for j, t in enumerate(STRENGTH):
        selected = {}
        for i, k in enumerate(names):
            views = panels(sums[j, i], owner)
            for view, rows in views.items():
                table.append(dict(rule=k, strength=t, view=view, **total(rows.sum(axis=0))))
            if k in ("direct128", "field128"):
                selected[k] = views
        if t in (1.0, 2.0):
            for view in ("absolute", "paired"):
                primary = paired(selected["field128"][view], selected["direct128"][view], boot)
                pairs.append(dict(strength=t, view=view, seed=5261, **primary))
    return table, pairs


def question_run():
    source = questions()
    names = list(readers("alice", 0))
    n = len(source.books)
    sums = np.zeros((len(STRENGTH), len(names), n, 4, 7))
    inventory = []
    started = time.perf_counter()
    for h in range(HEADS):
        memories = [readers(b, h) for b in BOOKS]
        for book, m in zip(BOOKS, memories, strict=True):
            if list(m) != names:
                raise ArithmeticError("Different readers in two books")
            for key, model in m.items():
                inventory.append(
                    dict(
                        book=book,
                        head=h,
                        rule=key,
                        entries=len(model.b),
                        bytes=model.size,
                        max_abs_value=float(np.max(np.abs(model.v))),
                        min_bias=float(np.min(model.b)),
                        max_bias=float(np.max(model.b)),
                    )
                )
        originals = [original(b, h) for b in BOOKS]
        for j, t in enumerate(STRENGTH):
            query = t * head(source.q, h).astype(float)
            truth = [response(query, m, 64) for m in originals]
            pred = [predict_many(query, m) for m in memories]
            for i, k in enumerate(names):
                token = parts(truth, [r[k] for r in pred])
                sums[j, i] += np.add.reduceat(token, source.end[:-1], axis=0)
        print("head", h, round(time.perf_counter() - started, 3), flush=True)
    if not np.all(np.isfinite(sums)):
        raise ArithmeticError("Nonfinite squared errors")
    np.savez(
        RESULTS / "tangent_questions.npz",
        methods=np.array(names),
        totals=sums,
        owner=source.books,
        lengths=np.diff(source.end),
        scale=np.array(STRENGTH),
    )
    table, pairs = grade_questions(names, sums, source.books)
    write("tangent_inventory", inventory)
    write("tangent_questions", table)
    write("tangent_pairs", pairs)
    for row in pairs:
        print(
            row["strength"],
            row["view"],
            *(round(float(row[k]), 5) for k in ("field", "direct", "delta", "lower", "upper")),
        )


def natural_head(b, h, source, offsets):
    """Store only pooled rows, additive moments and a binding to the locked code."""
    name = FOLDER / f"natural-{b}-{h:02}.npz"
    checks = tuple(
        digest(ROOT / s)
        for s in ("TANGENTS-READY.sha256", "TANGENTS-PINS-READY.sha256", "TANGENTS-GRADE.sha256")
    )
    if name.is_file():
        with np.load(name) as f:
            if tuple(f["checks"]) != checks:
                raise ArithmeticError("Stale novel results")
            return list(f["keys"]), f["sum"], f["doc"], f["query"]
    started = time.perf_counter()
    own = source.books == b
    mask = np.repeat(own, np.diff(source.end))
    cut = np.r_[0, np.cumsum(np.diff(source.end)[own])]
    q = head(projection(b, "q"), h)
    query = head(source.q[mask], h)
    teacher = original(b, h)
    goal = response(q, teacher, 64)
    keys = ["full"]
    doc = [pool(goal.y, offsets)]
    request = [pool(response(query, teacher, 64).y, cut)]
    sums = [contributions(goal, goal).sum(axis=0)]
    matched = {}
    for k, m in readers(b, h).items():
        keys.append(k)
        token = (m.k.tobytes(), m.v.tobytes(), m.b.tobytes())
        if token in matched:
            i = matched[token]
            doc.append(doc[i])
            request.append(request[i])
            sums.append(sums[i])
        else:
            matched[token] = len(doc)
            est = response(q, m, 256)
            doc.append(pool(est.y, offsets))
            request.append(pool(response(query, m).y, cut))
            sums.append(contributions(goal, est).sum(axis=0))
            del est
    print(b, h, len(q), len(matched), round(time.perf_counter() - started, 3), flush=True)
    tmp = name.with_suffix(".stage.npz")
    np.savez(tmp, keys=keys, sum=sums, doc=doc, query=request, checks=checks)
    tmp.replace(name)
    return keys, np.asarray(sums), np.asarray(doc), np.asarray(request)


def natural():
    source = questions()
    all_scores, addresses = [], []
    for b in BOOKS:
        with np.load(PREVIOUS / "output" / f"{b}-exact.npz") as origin:
            offsets = origin["offsets"].astype(int)
        if offsets[-1] != DIMS[b] or np.any(np.diff(offsets) <= 0):
            raise ArithmeticError("Unknown source unit")
        parts = [natural_head(b, h, source, offsets) for h in range(HEADS)]
        names = parts[0][0]
        if any(list(k) != list(names) for k, *_ in parts):
            raise ArithmeticError("Unexpected readers")
        record = np.sum([r[1] for r in parts], axis=0)
        doc = np.concatenate([r[2] for r in parts], axis=2)
        req = np.concatenate([r[3] for r in parts], axis=2)
        gold = labels(b)
        for k, r in zip(names, record, strict=True):
            all_scores.append(dict(book=b, rule=k, rows=DIMS[b], **total(r)))
        full = ranking(doc[0], req[0])

        def observed(k, d, q, b=b, gold=gold, full=full):
            for centered in (False, True):
                row = retrieval(ranking(d, q, centered), full, gold)
                addresses.append(dict(book=b, rule=k, centered=int(centered), **row))

        for i, k in enumerate(names):
            observed(k, doc[i], req[i])
        for channel, z in (("q", source.q), ("hidden", source.hidden)):
            observed(
                channel, pool(projection(b, channel), offsets), source.pool(z)[source.books == b]
            )
    write("tangent_novel", all_scores)
    write("tangent_retrieval", addresses)
    print(
        "full and hidden",
        [
            (r["book"], r["rule"], r["hit3"])
            for r in addresses
            if r["rule"] in ("full", "hidden") and not r["centered"]
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("test", choices=["questions", "novel"])
    args = parser.parse_args()
    if args.test == "questions":
        question_run()
    else:
        natural()
