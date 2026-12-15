"""Score all four readers on all requests only after every coefficient is fixed."""

import csv
import json
import time
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data import RESULTS, ROOT
from src.edge_data import digest
from src.index import BM
from src.rays_data import FOLDER, HEADS, PROBES, VOLUMES, archive, original, queries, source
from src.rays_score import (
    Evaluate,
    Observed,
    compare,
    decision,
    effects,
    metrics,
    resample,
    trajectory,
)
from src.tangent import response
from src.tangent_data import head, load
from src.tangent_metrics import unit

from .common import write


def verify():
    with (RESULTS / "rays_inputs.csv").open() as f:
        ids = {r["name"]: r["sha256"] for r in csv.DictReader(f)}
    for book in VOLUMES:
        for path in [source(book), *[archive(book, k) for k in ("k", "v", "queries", "means")]]:
            if digest(path) != ids[path.name]:
                raise ValueError(f"Unverified held-out input {path.name}")


def head_table(questions, h):
    file = FOLDER / f"test-{h:02}.npz"
    checks = tuple(
        digest(ROOT / s) for s in ("RAYS-READY.sha256", "RAYS-GRADE.sha256", "RAYS-INPUTS.sha256")
    )
    if file.exists():
        with np.load(file) as raw:
            if tuple(raw["checks"]) != checks:
                raise ArithmeticError("Stale grade")
            return (
                list(raw["methods"]),
                raw["observations"],
                raw["mass"],
                json.loads(str(raw["record"])),
            )
    start = time.perf_counter()
    x = head(questions.q, h).astype(float)
    ref = []
    engines = []
    lengths = []
    drift = 0.0
    sample = np.unique(np.linspace(0, len(x) - 1, 7, dtype=int))
    for book in VOLUMES:
        m = original(book, h)
        lengths.append(len(m.k))
        curve = trajectory(x, m)
        for t in PROBES:
            manual = response(x[sample] * t, m, 7)
            drift = max(
                drift,
                float(np.max(np.abs(manual.y - curve[t].y[sample]))),
                float(np.max(np.abs(manual.z - curve[t].z[sample]))),
            )
        if drift > 1e-8:
            raise ArithmeticError("Power sweep disagrees with direct reference")
        ref.append(curve)
        engines.append(Evaluate(load(FOLDER / f"fit-{book}-{h:02}.npz")))
        print("reference", h, book, round(time.perf_counter() - start, 2), flush=True)
    ready = time.perf_counter()
    methods = engines[0].names
    if not all(e.names == methods for e in engines):
        raise ValueError("Mismatched reader families")
    n, k = len(questions.owner), len(methods)
    samples = np.empty((len(PROBES), k, n, 6))
    mass = np.empty((len(PROBES), k + 1, n, len(VOLUMES)))
    scale = np.log(np.asarray(lengths, dtype=float))
    for j, t in enumerate(PROBES):
        errors = np.empty((k, len(x), 6))
        normal = np.empty((k + 1, len(x), len(VOLUMES)))
        for i in range(0, len(x), 512):
            part = slice(i, i + 512)
            target = Observed(
                np.stack([source[t].y[part] for source in ref]),
                np.stack([source[t].z[part] for source in ref]),
            )
            out = [e.read(t * x[part]) for e in engines]
            prediction = Observed(np.stack([m.y for m in out]), np.stack([m.z for m in out]))
            errors[:, part] = effects(target, prediction)
            normal[:-1, part] = np.moveaxis(prediction.z, 0, -1) - scale
            normal[-1, part] = target.z.T - scale
            del out, prediction
        samples[j] = np.add.reduceat(errors, questions.ptr[:-1], axis=1)
        mass[j] = np.add.reduceat(normal, questions.ptr[:-1], axis=1)
        del errors, normal
    if not np.isfinite(samples).all() or not np.isfinite(mass).all():
        raise ArithmeticError("Invalid accumulated scores")
    record = dict(
        head=h,
        direct_drift=drift,
        reference_seconds=ready - start,
        estimation_seconds=time.perf_counter() - ready,
        tokens=len(x),
        positions=sum(lengths),
        pairs=len(PROBES) * len(x) * sum(lengths),
    )
    tmp = file.with_suffix(".stage.npz")
    np.savez(
        tmp,
        methods=methods,
        observations=samples,
        mass=mass,
        checks=checks,
        record=json.dumps(record),
    )
    tmp.replace(file)
    print("ready", h, record["pairs"], drift, round(time.perf_counter() - start, 2), flush=True)
    return methods, samples, mass, record


def book_scores(questions):
    docs = [json.loads(source(i).read_bytes()) for i in VOLUMES]
    all_questions = sum((d["questions"] for d in docs), [])
    paragraphs = sum((d["docs"] for d in docs), [])
    ptr = np.cumsum([0, *[len(d["docs"]) for d in docs]])
    if len(all_questions) != len(questions.owner):
        raise ValueError("Mismatched question set")

    def reduce(x):
        return np.maximum.reduceat(x, ptr[:-1], axis=1)

    def tf(data):
        vector = TfidfVectorizer(dtype=np.float64)
        library = vector.fit_transform(data)
        return (vector.transform(all_questions) @ library.T).toarray()

    docs_mean = []
    groups = []
    for i in VOLUMES:
        with np.load(archive(i, "means")) as data:
            docs_mean.append(data["book"])
            groups.append(data["paragraphs"])
    q = unit(questions.hidden)
    return dict(
        largest=np.tile(np.diff([0, *np.cumsum([len(d["questions"]) for d in docs])]), (len(q), 1)),
        centroid=q @ unit(np.stack(docs_mean)).T,
        nearest=reduce(q @ unit(np.vstack(groups)).T),
        tfidf_document=tf([" ".join(d["docs"]) for d in docs]),
        tfidf_paragraph=reduce(tf(paragraphs)),
        bm25=reduce(BM(paragraphs).score(all_questions)),
    )


def accounting(methods):
    sizes = defaultdict(list)
    with (RESULTS / "rays_winners.csv").open() as f:
        for r in csv.DictReader(f):
            sizes[r["rule"], int(r["book"])].append(int(r["width"]))
    table = []
    for method in methods:
        for book in VOLUMES:
            width = np.array(sizes[method, book])
            if len(width) != 12 or not np.all(np.isin(width, [128, 256])):
                raise ValueError("Mixed configuration incomplete")
            extensive = len(set(width)) > 1
            base = 33280 * len(width)
            table.append(
                dict(
                    book=book,
                    rule=method,
                    narrow=int(np.sum(width == 128)),
                    wide=int(np.sum(width == 256)),
                    coefficients=base,
                    format_bytes=2 * int(extensive),
                    total=base + 2 * int(extensive),
                    runtime=int(width.sum()) * 65 * 4,
                    positions=len(np.load(archive(book, "k"), mmap_mode="r")),
                )
            )
    return table


def main():
    verify()
    query = queries()
    ids = np.searchsorted(np.array(VOLUMES), query.owner)
    moments, combined = None, None
    records = []
    for h in range(HEADS):
        names, x, z, stats = head_table(query, h)
        if moments is None:
            moments = np.zeros_like(x)
            combined = np.zeros_like(z)
            methods = names
        if names != methods:
            raise ArithmeticError("Reader order changed")
        moments += x
        combined += z
        records.append(stats)
    samples = resample(ids)
    table, intervals, links = [], [], []
    for j, t in enumerate(PROBES):
        full = combined[j, -1].argmax(axis=1)
        for i, method in enumerate(methods):
            table.append(dict(rule=method, strength=t, **metrics(moments[j, i].sum(axis=0))))
        for i, method in enumerate([*methods, "original"]):
            links.append(dict(rule=method, strength=t, **decision(combined[j, i], ids, full)))
        if t in (1.0, 2.0):
            a = moments[j, methods.index("field256")]
            b = moments[j, methods.index("direct")]
            intervals.extend(dict(strength=t, seed=7841, **row) for row in compare(a, b, samples))
    refs = book_scores(query)
    for k, v in refs.items():
        links.append(dict(rule=k, strength="", **decision(v, ids)))
    np.savez_compressed(
        RESULTS / "rays_panels.npz",
        methods=methods,
        strength=PROBES,
        totals=moments,
        mass=combined,
        owner=ids,
        lengths=np.diff(query.ptr),
        **{k + "_control": v for k, v in refs.items()},
    )
    for name, rows in [
        ("audit", records),
        ("scores", table),
        ("effects", intervals),
        ("origins", links),
        ("size", accounting(methods)),
    ]:
        write("rays_" + name, rows)
    for row in intervals:
        print(
            row["strength"],
            row["metric"],
            *(round(float(row[k]), 5) for k in ("field", "direct", "delta", "lower", "upper")),
        )
    for r in links:
        if r["strength"] in (1.0, 2.0, "") and (
            r["rule"] in refs or r["rule"] in ("field256", "original", "direct")
        ):
            print("origin", r["rule"], r["strength"], r["correct"], r["n"])


if __name__ == "__main__":
    main()
