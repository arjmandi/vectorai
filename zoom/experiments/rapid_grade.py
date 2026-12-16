"""Verify independent receipts before accessing the answer-location annotations."""

import csv
import sys

import numpy as np

from src.data import RESULTS
from src.edge_data import digest
from src.last_grade import complete
from src.rapid import ENCODERS
from src.rapid_grade import FIELDS, average, compare, select
from src.rapid_service import (
    BM,
    DIMS,
    DIRECT,
    FULL,
    NAMES,
    OPTIONS,
    PRIMARY,
    VARIABLE,
    FullRead,
    issue,
)
from src.vertex_data import FOLDER, TOTAL, text, titles
from src.vertex_study import verify

from .common import write
from .hop_eval import Evidence
from .rapid_fit import rows
from .rapid_training import HOME, check
from .twins_read import target as twins
from .volume_data import full, gold


def audit(b, split, r, x):
    n = len(x["questions"])
    path = HOME / "calls" / f"{split}-{b}.npz"
    if (
        int(r["book"]) != b
        or int(r["n"]) != n
        or digest(path) != r["sha256"]
        or digest(text(b)) != r["source"]
    ):
        raise ValueError("Check saved ranks and questions")
    with np.load(path, allow_pickle=False) as t:
        if tuple(t["names"]) != NAMES or tuple(t["columns"]) != DIMS:
            raise ValueError("Unregistered comparator")
        keys, m = t["keys"], t["metrics"]
    reps = 2 if split == "test" else 1
    if (
        keys.shape != (n, len(OPTIONS), 8)
        or keys.dtype != np.uint16
        or m.shape != (reps, n, len(OPTIONS), len(DIMS))
        or m.dtype != np.int64
        or keys.max() >= len(x["docs"])
        or np.any(np.diff(np.sort(keys, axis=-1), axis=-1) == 0)
        or m.min() < 0
        or m[..., 0].min() <= 0
        or int(r["calls"]) != reps * n * len(OPTIONS)
        or abs(float(r["seconds"]) - m[..., 0].sum() * 1e-9) > 1e-8
    ):
        raise ValueError("Invalid call or timer")
    np.testing.assert_array_equal(m[..., 0], m[..., 1:5].sum(-1))
    size = np.array([len(s.encode()) for s in x["docs"]])
    for j in range(reps):
        np.testing.assert_array_equal(m[j, ..., 8], size[keys].sum(-1))
        np.testing.assert_array_equal(m[j, ..., 5:9], m[0, ..., 5:9])
    if not all(m[trial, i, j, -1] == ordinal for trial, i, j, ordinal in issue(b, n, reps)):
        raise ValueError("Wrong service order")
    for j, p in enumerate(OPTIONS):
        depth, positions, proposed = m[0, :, j, 5:8].T
        want = len(size) if p == BM or p.rule == "full" else p.depth
        if not np.all(proposed == want) or np.any(depth > proposed):
            raise ValueError("Invalid depth")
        if p.mode in ("bm", "lex"):
            if depth.any() or positions.any():
                raise ValueError("Unexpected neural call")
        elif np.any(depth < 8) or np.any(positions < depth * 3) or np.any(positions > depth * 300):
            raise ValueError("Invalid number of paid interactions")
        elif p.rule in ("full", "fixed") and not np.all(depth == proposed):
            raise ValueError("Incomplete fixed read")
        elif p.rule == "prior" and not np.all(depth == p.parameter):
            raise ValueError("Wrong number of lexical nominees")
        elif p.rule == "positions" and np.any((depth > 8) & (positions > p.parameter)):
            raise ValueError("Budget overrun")
    return keys, m


def previous(b, keys):
    before = {}
    path = FOLDER / "calls" / f"{b}.npz"
    with (RESULTS / "last_test_calls.csv").open(newline="") as stream:
        r = next(r for r in csv.DictReader(stream) if int(r["book"]) == b)
    if r["sha256"] != digest(path):
        raise ValueError("Changed original calls")
    with np.load(path, allow_pickle=False) as t:
        for option, old in ((BM, "bm"), (FULL, "original"), (DIRECT, "lex128")):
            before[option] = t["ids"][:, tuple(t["methods"]).index(old)]
    with (RESULTS / "twins_test_ranks.csv").open(newline="") as stream:
        r = next(r for r in csv.DictReader(stream) if int(r["book"]) == b)
    if r["orders"] != digest(twins(b)):
        raise ValueError("Changed student calls")
    with np.load(twins(b), allow_pickle=False) as t:
        for mode in ENCODERS[:-1]:
            before[FullRead(mode)] = t[mode + "_both"][:, :8]
    results = []
    for p, old in before.items():
        new = keys[:, OPTIONS.index(p)]
        results.append(
            dict(
                book=b,
                name=p.name,
                n=len(keys),
                changed=int(np.any(new != old, axis=1).sum()),
                sets=int(np.any(np.sort(new, axis=1) != np.sort(old, axis=1), axis=1).sum()),
            )
        )
    return results


def expose(split):
    check(split)
    for name in ("RAPID-READ", "RAPID-TREES", "RAPID-GRADE"):
        verify(name + ".sha256")
    test = split == "test"
    if test:
        for name in ("RAPID-TEST", "RAPID-CHOICE", "LAST-HELD", "TWINS-TEST"):
            verify(name + ".sha256")
    else:
        verify("RAPID-VALID.sha256")
    cases = []
    versions = []
    for b, r in zip(titles(split), rows(split + "_calls"), strict=True):
        x = full(b)
        key, m = audit(b, split, r, x)
        if test:
            versions.extend(previous(b, key))
        cases.append((b, key, m))
    if sum(len(k) for _, k, _ in cases) != TOTAL[split][0]:
        raise ArithmeticError("Wrong request count")
    if test:
        write("rapid_test_parity", versions)
    return cases


def grade(cases):
    books, hops, panel, times = [], [], [], []
    for b, key, m in cases:
        meta = Evidence(full(b), gold(b))
        books.append(np.full(len(key), b))
        hops.append(meta.hops)
        records = []
        for j in range(len(OPTIONS)):
            fullset = complete(key[:, j], meta)
            hit = complete(key[:, j, :3], meta)[:, 1]
            records.append(np.column_stack((hit, fullset[:, 0], fullset[:, 2])))
        t = m[..., :9].mean(axis=0)
        t[..., :5] *= 1e-9
        panel.append(np.concatenate((np.stack(records, axis=1), t), axis=-1))
        times.append(m[..., 0].reshape(-1, len(OPTIONS)) * 1e-9)
    return tuple(np.concatenate(a) for a in (books, hops, panel, times))


def summarize(books, hops, panel, times):
    results = []
    for label, valid in (("all", books >= 0), ("four", hops == 4), ("drop37", books != 37)):
        if not valid.any() or (label == "drop37" and valid.all()):
            continue
        grouped = average(books, panel, valid)
        for j, p in enumerate(OPTIONS):
            subset = panel[valid, j]
            values = dict(zip(FIELDS, grouped[:, j].mean(axis=0), strict=True))
            d = times[:, j] if label == "all" else subset[:, 3]
            results.append(
                dict(
                    name=p.name,
                    subset=label,
                    n=len(subset),
                    works=len(grouped),
                    hits=int(subset[:, 0].sum()),
                    answers=int(subset[:, 1].sum()),
                    **values,
                    request_time=subset[:, 3].mean(),
                    p50=np.median(d),
                    p95=np.quantile(d, 0.95),
                    minimum=int(subset[:, 8].min()),
                    maximum=int(subset[:, 8].max()),
                )
            )
    return results


def main(split):
    if split not in ("val", "test"):
        raise ValueError("Bad comparison stage")
    cases = expose(split)
    books, hops, panel, times = grade(cases)
    outcomes = summarize(books, hops, panel, times)
    write(f"rapid_{split}_quality", outcomes)
    focus = {r["name"]: r for r in outcomes if r["subset"] == "all"}
    if split == "val":
        choices = select(focus)
        write("rapid_choices", choices)
        print(choices, flush=True)
    else:
        choices = rows("choices")
        adaptive = next(p for p in VARIABLE if p.name == choices[0]["name"])
        effects, frontier = compare(average(books, panel), adaptive)
        write("rapid_test_paired", effects)
        write("rapid_test_mixtures", frontier)
        changes = []
        for ref in (PRIMARY, DIRECT, FULL):
            for j, r in enumerate(OPTIONS):
                for label, ix in (("all", books >= 0), ("four", hops == 4)):
                    for k in (0, 1):
                        v = panel[ix, j, k] - panel[ix, OPTIONS.index(ref), k]
                        changes.append(
                            dict(
                                name=r.name,
                                reference=ref.name,
                                subset=label,
                                measure=FIELDS[k],
                                won=int((v > 0).sum()),
                                lost=int((v < 0).sum()),
                                tied=int((v == 0).sum()),
                            )
                        )
        write("rapid_test_changes", changes)
    for name, s in focus.items():
        print(
            name,
            s["hits"],
            s["answers"],
            round(s["hit"], 4),
            round(s["complete"], 4),
            round(s["seconds"] * 1e3, 3),
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1])
