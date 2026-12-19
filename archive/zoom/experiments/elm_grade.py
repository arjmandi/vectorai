"""Grade only sealed receipts. Answer keys never enter the writer or the routing code."""

import sys
from collections import Counter

import numpy as np

from src.council import committee_cost
from src.elm import REFERENCE, bill, board, finalists, qualify, reached
from src.elm_store import audit, cohort, load, methods, records, save_table, selection
from src.folio_data import data
from src.vantage_data import SIZES, require, table
from src.vantage_log import read
from src.velocity_apply import FOUR, charges
from src.velocity_fit import DEPTHS
from src.velocity_store import check_seals

from .velocity_select import load_models


def truth(split):
    result = {}
    for x in data(split):
        if x["source"] == "Gutenberg":
            continue
        for q in x["questions"]:
            k = q["question_unique_id"]
            z, d = q["gold_label"], q["difficult"]
            require(k not in result and z in (1, 2, 3, 4) and d in (0, 1))
            result[k] = (z - 1, d)
    require(len(result) == SIZES[split][1])
    return result


def charges_for(names, gates):
    vote = committee_cost(gates, "local")[1]
    result = {}
    for name in names:
        if name in ("tile", "raw28"):
            result[name] = FOUR
        else:
            d = DEPTHS.index(reached(name))
            result[name] = int(
                charges(gates["change"], False)[d] if name == "change28" else vote[d]
            )
    return result


def compare(z, y, hard, other):
    a = z == y
    b = other == y
    return dict(
        same=int(np.sum(z == other)),
        fixed=int(np.sum(a & ~b)),
        lost=int(np.sum(~a & b)),
        same_hard=int(np.sum((z == other) & hard)),
        hard_fixed=int(np.sum(a & ~b & hard)),
        hard_lost=int(np.sum(~a & b & hard)),
    )


def previous(article):
    log, _, r = read(article)
    stamp = table("deliveries")[article.number]
    require(all(stamp[k] == str(v) for k, v in r.items()))
    return [
        v for a in log["calls"] if a["queued"] and a["reader"] == REFERENCE for v in a["answer"]
    ]


def cases(phase, article, ledger, streams, gold, difficult, source, heads, targets, old=None):
    lengths = list(map(len, article.tails()))
    n = len(lengths)
    prefix = len(article.prefix())
    require(len(gold) == len(difficult) == n)
    writers = {w["layers"]: w for w in ledger["build"]}
    for name, answers in streams.items():
        z = np.asarray(answers)
        right = z == gold
        group = [q for q in ledger["calls"] if q["method"] == name]
        cost = Counter()
        for q in group:
            seq = lengths[q["start"] : q["end"]]
            cost.update(bill(name, prefix, seq, heads[name]))
        pairs = {}
        for tag, k in targets.items():
            ref = streams[k] if k else old
            require(len(ref) == n)
            pairs.update(
                {tag + "_" + a: v for a, v in compare(z, gold, difficult, np.asarray(ref)).items()}
            )
        w = writers[reached(name)]
        elapsed = sum(q["seconds"] for q in group) if phase == "transfer" else 0.0
        writer = w["seconds"] if phase == "transfer" else 0.0
        yield dict(
            article=article.number,
            source=source,
            method=name,
            n=n,
            difficult=int(difficult.sum()),
            correct=int(right.sum()),
            hard=int(right[difficult].sum()),
            **pairs,
            calls=len(group),
            length=prefix,
            tokens=sum(lengths),
            **cost,
            storage=w["bytes"],
            writer=writer,
            reader=elapsed,
            total=writer + elapsed,
        )


def totals(rows, names):
    result = []
    for k in names:
        sample = [r for r in rows if r["method"] == k]
        require(sample and len(sample) == len(rows) // len(names))
        a = {
            f: sum(r[f] for r in sample)
            for f in sample[0]
            if f not in ("article", "source", "method")
        }
        result.append(dict(method=k, **a))
    return result


def grade(phase, verify):
    require(phase in ("screen", "confirm", "transfer"))
    needs = [
        "ELM-PLAN",
        "ELM-CORE",
        "ELM-DRIVER",
        "ELM-GRADER",
        "VANTAGE-INPUTS",
        "ELM-" + phase.upper(),
        "VELOCITY-TRAIN-CODE",
        "VANTAGE-DELIVERIES",
    ]
    if phase != "screen":
        needs += ["ELM-SCREEN-CHOICES"]
    if phase == "transfer":
        needs += ["ELM-CONFIRM-CHOICES"]
    check_seals(*needs)
    names = methods(phase)
    heads = charges_for(names, load_models()[0])
    articles = cohort(phase)
    split = articles[0].split
    sources = [r["source"] for r in table("inputs") if r["split"] == split]
    # Check every saved commitment before opening the answer file.
    deliveries = []
    for a, r in zip(articles, records(phase + "_receipts"), strict=True):
        x, stamp = load(phase, a)
        streams, c = audit(phase, a, names, x)
        require(all(r[k] == str(v) for k, v in {**stamp, **c}.items()))
        deliveries.append((a, x, streams))
    keys = truth(split)
    rows = []
    targets = dict(vote=REFERENCE)
    if phase == "transfer":
        primary = selection("confirm")
        _, same = board(primary)
        targets.update(full="tile", primary=primary[0], cross=same[4])
    else:
        targets.update(earlier=None)
    for a, x, streams in deliveries:
        gold, difficult = np.asarray([keys.pop(k) for k in a.keys()], int).T
        old = None if phase == "transfer" else previous(a)
        rows.extend(
            cases(
                phase,
                a,
                x,
                streams,
                gold,
                difficult.astype(bool),
                sources[a.number],
                heads,
                targets,
                old,
            )
        )
    total = totals(rows, names)
    expected = dict(screen=180, confirm=354, transfer=509)[phase]
    require(len(rows) == len(names) * len(articles) and all(t["n"] == expected for t in total))
    save_table(phase + "_books", rows, verify)
    if phase != "transfer":
        ref = next(r for r in total if r["method"] == REFERENCE)
        chosen = finalists(total, phase == "screen")
        for r in total:
            r.update(shortfall=100 * float(qualify(r, ref)), selected=int(r["method"] in chosen))
        save_table(phase + "_all", total, verify)
        indexed = {r["method"]: r for r in total}
        save_table(phase + "_choices", [indexed[k] for k in chosen], verify)
        for k in [REFERENCE, *chosen]:
            print(
                phase,
                k,
                *[indexed[k][j] for j in ("correct", "hard", "blocks", "macs", "earlier_same")],
            )
    print("verified" if verify else "graded", phase, len(rows), len(names), expected)


if __name__ == "__main__":
    require(sys.argv[2:] in (["grade"], ["verify"]))
    grade(sys.argv[1], sys.argv[2] == "verify")
