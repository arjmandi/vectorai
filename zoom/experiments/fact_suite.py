"""Produce sealed candidate answers with fixed writers, before opening their scores."""

import sys
from itertools import batched, product
from time import perf_counter

import orjson
import zstandard as zstd

from src.fact_answer import Dictionary
from src.fact_decide import Evidence
from src.fact_document import integrated, output, substitute
from src.fact_history import Registry
from src.fact_lists import deliver, fields, scores
from src.fact_offer import charge, cost, predict
from src.fact_prices import fixed
from src.fact_time import duration
from src.two_reader import select_positions

from .fact_aliases import TRAIN_NAMES
from .fact_downstream import gather, prepare, shared
from .fact_gate import offers, prices
from .fact_history import REGISTRY
from .fact_lists import label
from .fact_more import retrieve
from .fact_roster import checked, panel, stored
from .fact_stack import lexicon
from .fact_targets import CHEAP, DEEP, load
from .two_titles import get

FINAL = ("flow64-4", "local64-4", "flow128-4", "local128-4", "span-3", "line-3")
THIRD = ("flow64-3", "local64-3", "flow128-3", "local128-3")
ABSENT = Dictionary({}, {}, {})
ROUTES = (
    "average",
    "shortcut_observe",
    "shortcut_cautious",
    "shortcut_alias",
    "all_edges",
    "quick",
    "learned",
)


def bare(p, f, history, tables, dictionary):
    record = Evidence.create(p, f, history, tables)
    stats = dict(articles=len(record.parts), remembered=sum(v is not None for v in record.store))
    out = {}
    for m in tables:
        first = record.peak(m, False)
        memorized = record.peak(m, True)
        out[m] = output(f, record.parts, first, dictionary, pay=stats)
        out[m + "_prior"] = output(f, record.parts, memorized, dictionary, history, pay=stats)
        if m in (CHEAP, DEEP):
            out[m + "_naive"] = output(f, record.parts, first, ABSENT, pay=stats)
            out[m + "_original"] = output(
                f, record.parts, memorized, dictionary, history, pay=stats, original=True
            )
            out[m + "_mass"] = output(
                f, record.parts, record.peak(m, False, "joint"), dictionary, pay=stats
            )
            out[m + "_mass_prior"] = output(
                f, record.parts, record.peak(m, True, "joint"), dictionary, history, pay=stats
            )
    return out


def event(name, writers):
    history = Registry.load(REGISTRY)
    dictionary = Dictionary.load(TRAIN_NAMES)
    models = prepare(name, writers[0], writers[1:])
    for p, _key, f in checked(name, "average"):
        yield p.row.qid, bare(p, f, history, models, dictionary)


def route(name):
    history = Registry.load(REGISTRY)
    dictionary = Dictionary.load(TRAIN_NAMES)
    table = prepare(name, CHEAP, [])
    for q, _key, f, choices in checked(name):
        cache = {}
        result = {}
        for policy in ROUTES:
            links = tuple(choices[policy])
            if links not in cache:
                p = panel(q, links)
                rec = Evidence.create(p, f, history, table)
                cache[links] = output(f, rec.parts, rec.peak(CHEAP), dictionary, history)
            result[policy] = cache[links]
        yield q.qid, result


def combine(name, writers):
    release = name.split("_")[0]
    history = Registry.load(REGISTRY)
    dictionary = Dictionary.load(TRAIN_NAMES)
    layers = ["static", *writers]
    readers = shared(release, layers)
    tables = prepare(name, writers[0], layers)
    for group in batched(checked(name, "average"), 128):
        items = [(p, f) for p, _gold, f in group]
        records, logits = gather(items, readers, tables, history)
        for k, ((p, f), data) in enumerate(zip(items, records, strict=True)):
            results = {}
            for m in ("combo", *layers):
                writer = writers[0] if m in ("combo", "static") else m
                scores_ = logits[m][k]
                for contract in ("anchor", "independent", "expand", "quote"):
                    q, chosen = data.select(writer, scores_, contract)
                    results[m + "_" + contract] = output(
                        f, data.parts, q, dictionary, history, chosen
                    )
                if m in writers:
                    q, chosen = data.select(writer, scores_, "anchor", prior=False)
                    results[m + "_unseen"] = output(f, data.parts, q, dictionary, None, chosen)
            yield p.row.qid, results


def reveal(name, writer):
    history = Registry.load(REGISTRY)
    dictionary = Dictionary.load(TRAIN_NAMES)
    table = prepare(name, writer, [])[writer]
    for p, _key, f in checked(name, "average"):
        x = Evidence.create(p, f, history, {writer: table})
        out = {}
        for prior in (False, True):
            quotes = x.peak(writer, prior)
            suffix = "_prior" if prior else ""
            for method, params in (
                ("fast", {}),
                ("full", dict(full=True)),
                ("simple", dict(tight=False)),
                ("both", dict(parallel=True)),
            ):
                res = integrated(
                    f,
                    x.parts,
                    quotes,
                    dictionary,
                    history if prior else None,
                    table,
                    x.store if prior else None,
                    **params,
                )
                if method != "fast":
                    res[-1]["drift"] = int(res[:5] != out["fast" + suffix][:5])
                out[method + suffix] = res
            out["direct" + suffix] = output(
                f, x.parts, quotes, dictionary, history if prior else None
            )
        yield p.row.qid, out


def marks(parts, selected):
    return tuple(
        (a.name, j) for a, v in zip(parts, selected, strict=True) for j in select_positions(v, 1.0)
    )


def lists(name, writer):
    release = name.split("_")[0]
    registry = Registry.load(REGISTRY)
    dictionary = Dictionary.load(TRAIN_NAMES)
    readers = shared(release, [writer])
    table = prepare(name, writer, [])
    source = table[writer]
    extra = retrieve(name, writer)
    selector = get(label(release, writer))
    terms = readers[1]
    for group in batched(checked(name, "average"), 128):
        items = [(p, f) for p, _key, f in group]
        stored_, logits = gather(items, readers, table, registry)
        out = [{} for item in group]
        for k in (4, 16):
            raw = [fields(p, f, source, extra, registry, terms, k) for p, f in items]
            estimates = scores(selector, raw)
            for i, ((_p, f), g, v, record) in enumerate(
                zip(items, raw, estimates, stored_, strict=True)
            ):
                dest = out[i]
                support = marks(record.parts, logits[writer][i])
                parts = tuple(r.part for r in g)
                candidates = sum(len(r.choices) for r in g)

                def package(
                    key,
                    s,
                    include=True,
                    cand=candidates,
                    parts_=parts,
                    f_=f,
                    support_=support,
                    dest_=dest,
                ):
                    bill = dict(
                        proposals=cand,
                        objects=sum(len(row) for row in s),
                        roles=len(s),
                        complete=int(all(s)),
                        duration=int(duration(f_)),
                    )
                    dest_[key] = deliver(f_, parts_, s, dictionary, registry, extra=bill)
                    if include:
                        dest_[key + "_independent"] = deliver(
                            f_, parts_, s, dictionary, registry, support_, False, bill
                        )
                        dest_[key + "_expand"] = deliver(
                            f_, parts_, s, dictionary, registry, support_, True, bill
                        )

                if k == 16:
                    package(
                        "first", tuple((a.prior or a.choices[0],) if a.choices else () for a in g)
                    )
                options = (
                    (("short", 0.5, True),)
                    if k == 4
                    else (
                        ("single", 1.01, False),
                        ("sets", 0.50, False),
                        ("fixed", 0.50, True),
                        ("high", 0.65, False),
                        ("higher", 0.80, False),
                    )
                )
                for label_, cut, keep in options:
                    values = tuple(
                        slot.choose(est, dictionary, cut, k, keep)
                        for slot, est in zip(g, v, strict=True)
                    )
                    package(label_, values, label_ in ("sets", "short", "fixed"))
        for (p, _f), row in zip(items, out, strict=True):
            yield p.row.qid, row


def apply_gates(tickets, plans):
    moves = {"none": 0, "all": charge(tickets, "all", 0)}
    for (method, pct), fee in plans.items():
        moves[method + "_" + str(pct)] = charge(tickets, method, fee)
    for a, b in product(range(4), range(16)):
        moves[f"fixed_{a}_{b}"] = fixed(tickets, a, b)
    return moves


def discounts(name):
    release = name.split("_")[0]
    history = Registry.load(REGISTRY)
    dictionary = Dictionary.load(TRAIN_NAMES)
    tables = prepare(name, CHEAP, [DEEP])
    models = load(release)
    terms = lexicon()
    fee = prices(release)
    for group in batched(checked(name, "average"), 256):
        items = [(p, f) for p, _gold, f in group]
        early = [Evidence.create(p, f, history, {CHEAP: tables[CHEAP]}) for p, f in items]
        tickets = predict(models, [offers(e, history, terms) for e in early])
        for (p, f), before, g in zip(items, early, tickets, strict=True):
            decisions = apply_gates(g, fee)
            # Teacher outputs only enter this replay after the purchase decisions.
            after = Evidence.create(p, f, history, {DEEP: tables[DEEP]})
            left, right = before.peak(CHEAP), after.peak(DEEP)
            full = cost(g, decisions["all"])
            stats = dict(
                articles=len(left),
                active=decisions["all"].bit_count(),
                base=sum(t.price for t in g),
                limit=full,
            )
            choices = {}
            answers = {}
            for policy, s in decisions.items():
                if s not in choices:
                    chosen = substitute(left, right, s)
                    pay = dict(
                        **stats,
                        opened=s.bit_count(),
                        work=cost(g, s),
                        unchanged=int(chosen == left),
                        same=int(chosen == right),
                    )
                    choices[s] = output(f, before.parts, chosen, dictionary, history, pay=pay)
                answers[policy] = choices[s]
            yield p.row.qid, answers


def predict_all(name, kind):
    if name.split("_")[1] not in ("control", "dev"):
        raise ValueError("Check partition")
    if kind == "small":
        return event(name, FINAL[:2])
    if kind == "final":
        return event(name, FINAL)
    if kind == "third":
        return event(name, THIRD)
    if kind == "direct":
        return route(name)
    if kind == "combine":
        return combine(name, FINAL)
    if kind == "joint":
        return combine(name, FINAL[:2])
    if kind == "integral":
        return reveal(name, CHEAP)
    if kind in ("sets", "localsets"):
        return lists(name, CHEAP if kind == "sets" else "local64-4")
    if kind == "discount":
        return discounts(name)
    raise ValueError(kind)


def run(name, kind):
    start = perf_counter()
    target = stored(name, kind)
    temp = target.with_suffix(".temporary.zst")
    with zstd.open(temp, "wb") as file:
        for i, (ident, choices) in enumerate(predict_all(name, kind), 1):
            file.write(orjson.dumps((ident, choices)) + b"\n")
            if i % 1000 == 0:
                print(name, kind, i, len(choices), round(perf_counter() - start, 3), flush=True)
    temp.replace(target)
    print(name, kind, "done", i, len(choices), round(perf_counter() - start, 3), flush=True)


if __name__ == "__main__":
    for job in sys.argv[2:]:
        run(job, sys.argv[1])
