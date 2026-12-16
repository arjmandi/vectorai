"""Grade only after construction and all new suffix calls. Work with article totals."""

import csv
import json
import random

import numpy as np

from .folio_data import BASE, ROOT, data, digest
from .folio_handles import commit, references

AXES = ("log_mass", "mass_rate", "response", "rate", "joint", "joint_rate")


def labels(split):
    truth = {}
    for x in data(split):
        if x["source"] != "Gutenberg":
            continue
        for q in x["questions"]:
            k = q["question_unique_id"]
            z, d = q["gold_label"], q["difficult"]
            if k in truth or z not in (1, 2, 3, 4) or d not in (0, 1):
                raise ValueError("Invalid annotation")
            truth[k] = (z - 1, d)
    return truth


def posterior(x):
    if x.ndim != 2 or x.shape[1] != 4 or not np.isfinite(x).all():
        raise ValueError("Expected finite four-choice scores")
    shifted = x - x.max(1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(1, keepdims=True))


def choice(x, ref, gold, hard):
    n = len(x)
    if (
        n == 0
        or x.shape != ref.shape
        or gold.shape != (n,)
        or hard.shape != (n,)
        or np.any((gold < 0) | (gold > 3))
        or hard.dtype != bool
    ):
        raise ValueError("Incompatible readout")
    u = posterior(x)
    v = posterior(ref)
    new = x.argmax(1)
    orig = ref.argmax(1)
    correct = new == gold
    was = orig == gold
    dist = np.exp(v)
    kl = (dist * (v - u)).sum(axis=1)
    if kl.min() < -1.0e-10:
        raise ArithmeticError("Negative divergence")
    idx = np.arange(n)
    return dict(
        correct=int(correct.sum()),
        hard_correct=int(correct[hard].sum()),
        hard_n=int(hard.sum()),
        same=int((new == orig).sum()),
        fixed=int((~was & correct).sum()),
        lost=int((was & ~correct).sum()),
        nll=float(-u[idx, gold].sum()),
        kl=float(np.maximum(0.0, kl).sum()),
        tv=float(0.5 * np.abs(np.exp(u) - dist).sum()),
        regret=float((dist[idx, orig] - dist[idx, new]).sum()),
    )


def check_trace(x):
    methods = x["writer"]["methods"]
    n = x["n"]
    records = x["calls"]
    if (
        x["short"]
        or n <= 0
        or len(records) != n * len(methods)
        or commit(x["writer"]) != x["commit"]
    ):
        raise ValueError("Incomplete trial")
    if not {"blank", "native", "full", "int4"}.issubset(methods):
        raise ValueError("Missing controls")
    # JSON serialization deliberately sorts object keys. Reconstruct the original
    # ordering from the first permutation and require that every later order agrees.
    rng = random.Random(x["seed"])
    order = list(range(len(methods)))
    rng.shuffle(order)
    first = [r["name"] for r in records[: len(methods)]]
    sequence = [first[i] for i in np.argsort(order)]
    if set(sequence) != set(methods):
        raise ValueError("Incomplete permutation")
    count = 0
    ask = 0
    by = {k: [] for k in methods}
    for i in range(n):
        actual = sequence.copy()
        if i == 0:
            actual = first
        else:
            rng.shuffle(actual)
        width = records[count]["n"]
        ask += width
        for slot, tag in enumerate(actual):
            r = records[count]
            count += 1
            if (r["row"], r["pass_id"], r["name"], r["slot"], r["n"]) != (i, 0, tag, slot, width):
                raise ValueError("Unexpected call schedule")
            if not np.isfinite(r["seconds"]) or r["seconds"] <= 0:
                raise ValueError("Uncharged call")
            by[tag].append(r)
    if ask != x["ask"]:
        raise ValueError("Unmatched input")
    for tag, m in methods.items():
        charge = sum(x["writer"]["charges"][k] for k in m["stages"].split("|"))
        if m["bill"] != charge or not 0 < charge <= x["setup"] or not 0 < m["kept"] <= m["offset"]:
            raise ArithmeticError("Invalid setup cost")
        if m["offset"] != (8 if tag == "blank" else x["prefix"]):
            raise ArithmeticError("Wrong positions")
    if sum(r["seconds"] for r in records) > x["serve"] + 1.0e-6:
        raise ArithmeticError("Serving time undercharged")
    return by


def summarize(x, truth, indices):
    by = check_trace(x)
    if len(indices) != x["n"] or len(set(indices)) != len(indices):
        raise ValueError("Wrong number of questions")
    gold, hard = np.array([truth[k] for k in indices], int).T
    target = np.array([v["logits"] for v in by["native"]], float)
    rows = []
    for name, r in by.items():
        scores = np.array([v["logits"] for v in r], float)
        if name == "full":
            if x["max_drift"] != float(np.max(np.abs(scores - target))) or x[
                "disagreements"
            ] != int((scores.argmax(1) != target.argmax(1)).sum()):
                raise ArithmeticError("Reference changed")
        times = [v["seconds"] for v in r]
        rows.append(
            dict(
                article=x["article"],
                n=x["n"],
                ask=x["ask"],
                prefix=x["prefix"],
                **x["writer"]["methods"][name],
                serve=sum(times),
                **choice(scores, target, gold, hard.astype(bool)),
            )
        )
    return rows


def diagnose(x, layers=36):
    trace = x["trace"]
    if not trace:
        return []
    methods = set(x["writer"]["methods"]) - {"native", "blank"}
    keys = {(r["name"], r["layer"]) for r in trace}
    if keys != {(name, i) for name in methods for i in range(layers)} or len(trace) != len(keys):
        raise ValueError("Missing layer/head evaluation")
    rows = []
    for name in sorted(methods):
        r = [v for v in trace if v["name"] == name]
        row = dict(article=x["article"], name=name)
        for key in ["n", *AXES, *(tag + "_norm" for tag in AXES)]:
            v = sum(t[key] for t in r)
            if not 0 <= v < np.inf:
                raise ValueError("Invalid head error")
            row[key] = v
        rows.append(row)
    return rows


def aggregate(rows):
    if (
        len(set(r["article"] for r in rows)) != len(rows)
        or not rows
        or len(set(r["name"] for r in rows)) != 1
    ):
        raise ValueError("One method, each article once")

    def total(k):
        return sum(r[k] for r in rows)

    n = total("n")
    shared = total("bill")
    service = total("serve")
    return dict(
        name=rows[0]["name"],
        books=len(rows),
        n=n,
        hard_n=total("hard_n"),
        accuracy=total("correct") / n,
        hard=total("hard_correct") / total("hard_n") if total("hard_n") else "",
        agreement=total("same") / n,
        repaired=total("fixed"),
        harmed=total("lost"),
        nll=total("nll") / n,
        kl=total("kl") / n,
        tv=total("tv") / n,
        regret=total("regret") / n,
        bytes=total("bytes"),
        kept=total("kept"),
        build=shared,
        serve=service,
        wall=shared + service,
        ms=1.0e3 * service / n,
    )


def charges(rows):
    summary = {
        k: aggregate([x for x in rows if x["name"] == k]) for k in sorted({x["name"] for x in rows})
    }
    reference = summary["native"]
    for row in summary.values():
        if (row["n"], row["books"]) != (reference["n"], reference["books"]):
            raise ArithmeticError("Different query set")
        fixed = row["build"] - reference["build"]
        rate = (reference["serve"] - row["serve"]) / row["n"]
        row.update(
            ratio=reference["bytes"] / row["bytes"],
            read_ratio=reference["serve"] / row["serve"],
            total_ratio=reference["wall"] / row["wall"],
            extra_write=fixed,
            saved_ms=rate * 1.0e3,
            crossover=max(0.0, fixed / rate) / row["books"] if rate > 0 else "",
        )
    return list(summary.values())


def local_average(rows):
    if not rows:
        raise ValueError("No observations")
    count = sum(v["n"] for v in rows)
    out = {}
    for s in AXES:
        num = sum(v[s] for v in rows)
        den = count if s in ("log_mass", "mass_rate") else sum(v[s + "_norm"] for v in rows)
        if num < 0 or den <= 0:
            raise ValueError("Cannot normalize field residual")
        out[s] = (num / den) ** 0.5
    return dict(name=rows[0]["name"], instances=count, **out)


def retrieval(study, split, articles):
    source = references(split)
    items = []
    for num in articles:
        pair = source[num]
        with (ROOT / f"results/folio_{study}_{num}.csv").open() as f:
            (entry,) = csv.DictReader(f)
        path = BASE / "runs" / study / f"{num:03d}.json"
        raw = path.read_bytes()
        if digest(raw) != entry["sha256"]:
            raise ValueError("Run modified")
        x = json.loads(raw)
        doc = pair.open()
        if (
            x["split"] != split
            or x["article"] != num
            or x["suffix"] != commit(pair.requests()["tails"])
            or (x["writer"]["prefix"], x["writer"]["repeat"])
            != (commit(doc.prefix), commit(doc.repeat))
        ):
            raise ValueError("Input changed")
        items.append((x, pair))
    return items
