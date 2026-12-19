"""Summarize only training links, then predict marginal support and directed transitions."""

import re
import sys
from time import perf_counter

import numpy as np

from src.edge_data import digest
from src.reciprocal_data import DIR, KINDS, MIN_WORDS, SEED, D, Edition, examples
from src.subjects import norm
from src.vertex_study import verify

from .common import write
from .rooted_data import files, load, tab
from .volume_data import gold


def questions():
    return files("train")


def verify_inputs():
    for k in ("PLAN", "FIT", "SAMPLE"):
        verify(f"RECIPROCAL-{k}.sha256")


def links(inputs):
    import pyarrow.parquet as pq

    from .hop_data import FILES, HOME

    result = []
    observed = set()
    for name in sorted(FILES):
        if not name.startswith("hop_4-"):
            continue
        path = HOME / name
        if digest(path) != FILES[name]["sha256"]:
            raise ValueError("Check original link source")
        data = pq.read_table(path, columns=["question", "keywords"], use_threads=False)
        for q, raw in zip(data["question"].to_pylist(), data["keywords"].to_pylist(), strict=True):
            if q not in inputs:
                continue
            if q in observed:
                raise ArithmeticError("Duplicate training question")
            observed.add(q)
            terms = [norm(re.sub(r"^\s*\d+\s*:\s*", "", s)) for s in raw.splitlines()]
            if len(terms) != 4 or not all(terms):
                raise ValueError("Missing keyword")
            first = [p for p in inputs[q] if terms[0] in p]
            result.append([len(first), *(sum(t in p for p in first) for t in terms[1:])])
    if len(result) != 428:
        raise ArithmeticError("Incomplete diagnostic")
    rows = []
    for j, v in enumerate(np.array(result).T):
        for quantile in [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]:
            rows.append(
                dict(
                    other=j + 1,
                    n=len(v),
                    percentile=quantile,
                    passages=np.quantile(v, quantile),
                )
            )
    return rows


def path(b):
    return DIR / f"examples-{b}.npz"


def model_file(name):
    if name not in KINDS:
        raise ValueError(name)
    return DIR / f"link-{name}.cbm"


def sample(x, meta):
    rng = np.random.default_rng(SEED + x.book)
    book = Edition.load(x)
    nodes, pairs, first, second = [], [], [], []
    minimum = []
    missing = 0
    for j, target in enumerate(meta["target"]):
        sets = [meta["aligned"][t] for t in target]
        if not all(len(s) == 1 for s in sets):
            continue
        chosen = {s[0] for s in sets}
        if len(chosen) != len(target):
            continue
        q = book.prepare(j)
        u, v = examples(q, chosen, rng)
        nodes.append(u)
        pairs.append(v)
        seen = np.isin(x.ids[j], list(chosen))
        first.append(seen)
        second.append(np.isin(q.ids[:512], list(chosen)))
        minimum.extend(book.words[list(chosen)])
        missing += len(chosen) - int(seen.sum())
    record = {}
    for kind, a in zip(("nodes", "pairs"), (nodes, pairs), strict=True):
        for k, entries in zip(("x", "y", "w"), zip(*a, strict=True), strict=True):
            record[f"{kind}_{k}"] = np.concatenate(entries)
    p = path(x.book)
    np.savez(p, **record)
    if min(minimum) < MIN_WORDS:
        raise ArithmeticError("A training source did not qualify")
    stats = dict(
        book=x.book,
        all=len(x.qs),
        n=len(nodes),
        passages=len(x.docs),
        eligible=len(book.eligible),
        marked=len(minimum),
        shortest=min(minimum),
        outside=missing,
        nodes=len(record["nodes_y"]),
        edges=len(record["pairs_y"]),
        sha256=digest(p),
    )
    before = np.stack(first)
    after = np.stack(second)
    bins = []
    for k in (8, 16, 32, 64):
        if after.shape[1] < k:
            raise ValueError("Too few candidates")
        bins.append(
            dict(
                book=x.book,
                depth=k,
                n=len(first),
                sources=len(minimum),
                original=before[:, :k].sum(),
                filtered=after[:, :k].sum(),
            )
        )
    return stats, bins


def prepare():
    verify_inputs()
    DIR.mkdir(exist_ok=True)
    inputs, sheets, cut = {}, [], []
    for b, item in questions().items():
        t = perf_counter()
        x = load(b, item)
        docs = [norm(p) for p in x.docs]
        inputs.update(dict.fromkeys(x.qs, docs))
        row, tiers = sample(x, gold(b))
        row["seconds"] = perf_counter() - t
        sheets.append(row)
        cut.extend(tiers)
        print("examples", b, row["n"], row["edges"], round(row["seconds"], 3), flush=True)
    if (
        len(inputs) != 1643
        or sum(r["n"] for r in sheets) != 1633
        or sum(r["marked"] for r in sheets) != 4129
    ):
        raise ArithmeticError("Wrong set of training labels")
    write("reciprocal_examples", sheets)
    write("reciprocal_filter", cut)
    write("reciprocal_terms", links(inputs))


def inputs(kind, records):
    batches = []
    for b, row in zip(questions(), records, strict=True):
        p = path(b)
        if b != int(row["book"]) or digest(p) != row["sha256"]:
            raise ValueError("Changed inputs")
        with np.load(p) as t:
            batches.append(tuple(t[f"{kind}_{f}"] for f in ("x", "y", "w")))
    return tuple(np.concatenate(a) for a in zip(*batches, strict=True))


def train(x, y, w, name):
    from catboost import CatBoost, Pool

    m = CatBoost(
        dict(
            loss_function="CrossEntropy",
            iterations=224,
            depth=6,
            learning_rate=0.075,
            l2_leaf_reg=8.0,
            border_count=64,
            random_seed=SEED,
            thread_count=1,
            bootstrap_type="No",
            random_strength=0.0,
            verbose=False,
            allow_writing_files=False,
        )
    )
    x = np.require(x, dtype="f", requirements=["C"])
    if x.ndim != 2 or not np.isfinite(x).all() or not (w >= 1).all():
        raise ValueError("Bad features")
    start = perf_counter()
    m.fit(Pool(x, label=y, weight=w / w.mean(), thread_count=1))
    elapsed = perf_counter() - start
    dest = model_file(name)
    m.save_model(str(dest))
    new = CatBoost().load_model(str(dest))
    sel = x[:1024]
    check = new.predict(sel, prediction_type="RawFormulaVal", thread_count=1)
    if not np.array_equal(check, m.predict(sel, prediction_type="RawFormulaVal", thread_count=1)):
        raise ArithmeticError("Model changed")
    return dict(
        kind=name,
        examples=len(y),
        positive=(y > 0).sum(),
        labels=float(np.sum(y, dtype=float)),
        total=float(w.sum()),
        mass=float(w @ y),
        width=x.shape[1],
        seconds=elapsed,
        bytes=dest.stat().st_size,
        sha256=digest(dest),
    )


def fit():
    verify_inputs()
    verify("RECIPROCAL-FIT-CODE.sha256")
    verify("RECIPROCAL-EXAMPLES.sha256")
    records = tab("reciprocal_examples")
    result = []
    for source, names in (("nodes", KINDS[:1]), ("pairs", KINDS[1:])):
        x, y, w = inputs(source, records)
        for name in names:
            r = train(x[:, :-D] if name == "separate" else x, y, w, name)
            result.append(r)
            print("trained", name, r["examples"], r["mass"], round(r["seconds"], 3), flush=True)
        del x, y, w
    write("reciprocal_fits", result)


if __name__ == "__main__":
    {"examples": prepare, "fit": fit}[sys.argv[1]]()
