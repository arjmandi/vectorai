"""Time the host operations alone and prove replay equivalence at each boundary."""

import sys
from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np

from src.data import RESULTS
from src.grove import MODEL, SOURCE
from src.guten import Shelf, check
from src.guten_clauses import describe
from src.guten_service import FIELDS, Index
from src.guten_terms import Dictionary
from src.native import extension
from src.pool import METHODS, memory
from src.pool_model import observations
from src.punct import Packed
from src.sparse_budget import INDEX
from src.sparse_model import TARGETS
from src.spruce import Compiled
from src.spruce_clauses import describe as fast_clauses
from src.spruce_service import serve
from src.velocity_store import check_seals

from .common import write
from .guten_data import catalog, inputs
from .pool_capture import load
from .pool_fit import models
from .pool_grade import views
from .pool_select import budget
from .pool_write import restore
from .reader_replay import records

POLICY = INDEX["second_1_8_5"]
REPEATS = 3
COSTS = ("seconds", "search", "rank", "decide", "resolve", "format", "encode", "issue")
WORK = ("reply", "syntax", "pairs", "calls", "tokens", "solves", "waves", "rounds", "output")
KEYS = ("reader_work", "reply_raw", "reply_margin", "coords", "starts", "other")


def sources():
    writer = {r["book"]: r for r in records("pool_write") if r["model"] == MODEL}
    paid = {r["book"]: r for r in records("pool_capture")}
    check(len(writer) == len(paid) == 100)
    return writer, paid


@dataclass(frozen=True)
class Replay:
    data: dict
    q: np.ndarray
    meta: dict

    def encode(self, questions):
        check(len(questions) == len(self.q))
        return self.q, {k: int(self.meta["question_" + k]) for k in ("pieces", "padded")}

    def read(self, i, j, plan):
        check(np.array_equal(plan["ids"][i, j], self.data["ids"][i, j]))
        result = {k.removeprefix("reply_"): self.data[k][i, j][:, None] for k in KEYS}
        n, c = result["reader_work"].sum((0, 1)).tolist()
        # Placeholders for the interface checks only. Padded work and batches cannot be
        # inferred from these captures and never enter a price or a published column.
        info = {k: 0 for k in FIELDS}
        info.update(tokens=n, padded=n, calls=c, pairs=len(i), batches=1)
        return result, info


def index_for(m, writer):
    book = inputs(m)
    shelf = Shelf.build(book.chunks)
    info = writer[m["book"]]
    raw = restore(m, info)
    idx = Index(shelf, (Packed.build(shelf), Dictionary.build(shelf)), memory(raw, "late"))
    return idx, book.questions, raw["question"], info


def expected():
    data = views("test")
    mode = METHODS.index(SOURCE)
    count, rounds, tokens = budget(data, mode).trace(POLICY)
    pos = (np.arange(60)[:, None], mode, np.arange(30)[None, :], count.reshape(60, 30))
    return dict(
        starts=data["starts"][pos],
        gain=data["gain"][pos],
        count=count.reshape(60, 30),
        rounds=rounds.reshape(60, 30),
        tokens=tokens.reshape(60, 30),
        initial=data["initial"][:, mode],
        reply=data["reply"][:, mode],
    )


def match(output, other):
    for k in WORK:
        check(output.stats[k] == other.stats[k], f"Work changed for {k}")
    check(set(output.inputs) == set(other.inputs))
    for k, v in output.inputs.items():
        check(np.array_equal(v, other.inputs[k]), f"Mismatch in {k}")
    for k in ("score", "counts", "order"):
        check(np.array_equal(getattr(output.proof.paid, k), getattr(other.proof.paid, k)), k)


def examine(a, b, source, baseline):
    # This additional traversal is untimed. Check both raw outputs of the location
    # ensemble, prior to blending. Verify every expanded clause in every wave.
    match(a, b)
    p, u = a.proof, b.proof
    old, new = p.models, u.models
    check(set(p.context) == set(u.context) == (set(source.data) - {"reader_work"}) | {"fusion"})
    seen = p.paid.seen
    total = 0
    for k, v in p.context.items():
        check(np.array_equal(v, u.context[k]), k)
        if k not in KEYS:
            if k != "fusion":
                check(np.array_equal(v, source.data[k]), k)
            total += v.size
        else:
            check(np.array_equal(v[seen], source.data[k][seen]), k)
    out = dict(
        plan_values=total,
        initial=0,
        read=0,
        syntax_rows=0,
        reply_rows=0,
        syntax_inputs=0,
        reply_inputs=0,
        location_inputs=0,
        predictions=0,
    )
    for k in ("initial", "read"):
        x, y = (observations(t.context, SOURCE, k) for t in (p, u))
        ix = np.ones_like(seen) if k == "initial" else seen
        check(x.names == y.names and np.array_equal(x.x[ix], y.x[ix]))
        out["location_inputs"] += int(x.x[ix].size)
        out[k] = int(ix.sum())
        for target in TARGETS:
            left, right = (
                old.predict(k, target, x.names, x.x[ix]),
                new.predict(k, target, y.names, y.x[ix]),
            )
            check(np.array_equal(left, right), f"Changed head {k}.{target}")
            out["predictions"] += left.size
        if baseline is not None:
            check(
                np.array_equal(
                    old.location(k, x)[ix], baseline["initial" if k == "initial" else "reply"][ix]
                )
            )
    h = a.inputs["expanded"]
    for wave in range(1, int(h.max()) + 1):
        for kind in ("reply", "syntax"):
            i, j = np.nonzero((h == wave) & (seen == (kind == "reply")))
            if not len(i):
                continue
            d = describe(*p.index.library, p.questions, p.context, i, j, kind)
            e = fast_clauses(u.index.library[0], u.search, u.questions, u.context, i, j, kind)
            check(
                d.names == e.names
                and all(
                    np.array_equal(getattr(d, s), getattr(e, s))
                    for s in ("spans", "groups", "sizes", "x")
                )
            )
            check(np.array_equal(old.extent(kind, d), new.extent(kind, e)), kind)
            out[kind + "_rows"] += len(d.x)
            out[kind + "_inputs"] += d.x.size
            out["predictions"] += len(d.x)
    if baseline is not None:
        for k, r in (
            ("starts", a.inputs["starts"]),
            ("gain", a.inputs["gain"]),
            ("count", seen.sum(1)),
            ("rounds", a.inputs["history"].max(1)),
            ("tokens", a.inputs["work"][:, :, 0].sum(1)),
        ):
            check(np.array_equal(r, baseline[k]), "Changed replay " + k)
    return out


def measure(m, number, src, pair, baseline, repeats=REPEATS):
    writer, replies = src
    idx, questions, q, meta = index_for(m, writer)
    data = load(m, replies[m["book"]])[1][SOURCE]
    source = Replay(data, q, meta)
    received = {}
    records = []
    for rep in range(repeats):
        for slot in (0, 1):
            fast = (number + rep + slot) % 2
            y = serve(POLICY, source, pair[fast], idx, questions, bool(fast))
            records.append(
                dict(
                    book=m["book"],
                    repeat=rep,
                    slot=slot,
                    fast=fast,
                    **{k: y.stats[k] for k in (*COSTS, *WORK)},
                )
            )
            if fast in received:
                match(received[fast], y)
            received[fast] = y
    checks = examine(received[0], received[1], source, baseline)
    return records, dict(book=m["book"], **checks)


def systems():
    t = clock()
    old = models(SOURCE)
    u = clock()
    extension("spruce_rank")
    new = Compiled(old)
    v = clock()
    tests = new.audit(old)
    return (old, new), tests, dict(original=u - t, compile=v - u, probe=clock() - v)


def main(pilot):
    check_seals(
        "SPRUCE-PLAN",
        "SPRUCE-CORE",
        "SPRUCE-HOST-CODE",
        "PUNCT-CODE",
        "POOL-CORE",
        "POOL-FIT",
        "POOL-FIT-CODE",
        "POOL-WRITE",
        "POOL-WRITE-CODE",
        "POOL-CAPTURE-CODE",
        "POOL-OBSERVATIONS",
        "POOL-CHOICE",
        "DEFER-CORE",
        "GUTEN-SESSION",
    )
    start = "spruce_host" + ("_pilot" if pilot else "")
    check(
        all(
            not (RESULTS / (start + s + ".csv")).exists()
            for s in ("", "_tests", "_audit", "_start")
        )
    )
    src = sources()
    pair, probes, bill = systems()
    t = clock()
    warm = measure(catalog("train")[0], 0, src, pair, None)
    bill["warm"] = clock() - t
    if pilot:
        cost, audit = warm[0], [warm[1]]
    else:
        check_seals("SPRUCE-HOST-PILOT")
        saved = expected()
        cost, audit = [], []
        for n, m in enumerate(catalog("test")):
            rec, exam = measure(m, n, src, pair, {k: x[n] for k, x in saved.items()})
            cost += rec
            audit.append(exam)
            print(
                n + 1,
                m["book"],
                exam["predictions"],
                *[
                    round(float(np.median([r["seconds"] for r in rec if r["fast"] == i])), 6)
                    for i in (0, 1)
                ],
                flush=True,
            )
    for suffix, data in (("", cost), ("_tests", probes), ("_audit", audit), ("_start", [bill])):
        write(start + suffix, data)
    print("verified", len(cost), len(audit), sum(r["predictions"] for r in audit), bill, flush=True)


if __name__ == "__main__":
    check(sys.argv[1:] in (["pilot"], ["run"]))
    main(sys.argv[1] == "pilot")
