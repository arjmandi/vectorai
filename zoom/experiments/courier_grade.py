"""Grade only sealed live invoices. Reproduce the pooled decision from aggregate totals."""

import argparse
import csv

import numpy as np
import pandas as pd

from src.courier_contract import BATCH, BLOCK, CONTROL, JOBS, SEED, decode, validate, validate_lists
from src.courier_stats import METRICS, NUMERIC, Panel, conclusion, reduce_articles
from src.data import CACHE, RESULTS
from src.edge_data import digest
from src.vertex_study import verify

from .common import score, write
from .recovery_panels import read, workload


def registry():
    verify("COURIER-MENU.sha256")
    with (RESULTS / "courier_menu.csv").open() as f:
        rows = list(csv.DictReader(f))
    (primary,) = [v["method"] for v in rows if "primary" in v["aliases"].split("|")]
    labels = tuple(v["method"] for v in rows)
    if labels[: len(CONTROL)] != CONTROL or len(labels) != len(set(labels)):
        raise ValueError("Check prior conditions")
    return labels, primary


def grades(data, ids, returned, answer, pool, late, hard):
    validate(returned, len(data.docs))
    pos, left, right, _, _, rank = returned.T
    results = []
    for i, j, b, e in zip(ids, pos, left, right, strict=True):
        page = data.docs[j]
        if e > len(page) or not page[b:e].strip():
            raise ValueError("Invalid answer")
        results.append(score(page[b:e], data.refs[i]))
    em, f1 = np.asarray(results).T
    hit = pos == data.labels[ids]
    agreed = np.all(answer[:, :3] == returned[:, :3], axis=1)
    mismatch = pool[np.arange(len(ids)), rank] != pos
    return np.column_stack([f1, hit, late * f1, hard * f1, em, hit * f1, agreed, mismatch])


def clock(job, labels):
    def csv_table(stem):
        return pd.read_csv(RESULTS / f"courier_{job}_{stem}.csv")

    setup = csv_table("setup").set_index("category")
    runtime = csv_table("run")
    if len(runtime) != 1 or set(setup.index) != {"direct", "single"}:
        raise ValueError("Missing build")
    t = runtime.iloc[0]
    if not (
        t.panel == job
        and t.requests == 10000
        and t.warmups == 16
        and t.methods == len(labels)
        and t.batch == BATCH
        and t.block == BLOCK
    ):
        raise ValueError("Wrong service settings")
    events = csv_table("blocks")
    blocks = int(np.ceil(10000 / BLOCK))
    if len(events) != blocks * len(labels) or not np.isfinite(events.seconds).all():
        raise ValueError("Missing times")
    rand = np.random.default_rng(SEED)
    for k in range(blocks):
        v = events[events.block == k].sort_values("position")
        if not (
            np.array_equal(v.position, np.arange(len(labels)))
            and np.array_equal(v.method, rand.permutation(labels))
        ):
            raise ValueError("Changed timing order")
    rows = []
    stages = [k for k in events if k.startswith("time_")]
    if np.max(np.abs(events[stages].sum(axis=1) - events.seconds)) > 1.0e-6:
        raise ArithmeticError("Unaccounted service time")
    billed = {}
    sizes = np.minimum(BLOCK, 10000 - np.arange(0, 10000, BLOCK))
    for label in labels:
        kind = "direct" if label == "fixed8" else "single"
        actual = events[events.method == label].sort_values("block")
        if not np.array_equal(actual.n, sizes):
            raise ValueError("Wrong block sizes")
        if label not in CONTROL:
            cap = decode(label).cap
            if (
                np.any(actual.layers > 12 * cap * actual.n)
                or np.any(actual.padded_layers < actual.layers)
                or np.any(actual.waves > 3)
                or np.any(actual.pairs != actual.reads)
                or np.any(actual.tokens != actual.raw)
                or np.any(actual.padded < actual.raw)
            ):
                raise ArithmeticError("Check new service limits")
        billed[label] = actual
        elapsed = float(actual.seconds.sum())
        fixed = float(setup.loc[kind, "build"] + setup.loc[kind, "reopen"])
        fields = [k for k in events if k not in ("method", "block", "n", "position", "seconds")]
        rows.append(
            dict(
                panel=job,
                method=label,
                n=10000,
                setup=fixed,
                service=elapsed,
                seconds=fixed + elapsed,
                index_bytes=int(setup.loc[kind, "index_bytes"]),
                **{k: actual[k].sum(min_count=1) for k in fields},
            )
        )
    return rows, billed, t.sha256


def panel(job, data, labels):
    rows, billed, expected = clock(job, labels)
    name = CACHE / "courier" / f"{job}.npz"
    if digest(name) != expected:
        raise ArithmeticError("Private response archive changed")
    costs = np.column_stack([billed[k].seconds for k in labels])
    base = np.array([v["setup"] for v in rows])
    with np.load(name) as archive:
        ids = archive["questions"]
        if not np.array_equal(ids, workload(data)[:10000]):
            raise ValueError("Wrong workload")
        v = archive["proposals"]
        if v.shape != (len(ids), 2, 8):
            raise ValueError("Bad candidate records")
        pool, order = v[:, 0], v[:, 1]
        validate_lists(pool, order)
        target = pool == data.labels[ids, None]
        late = target[:, 3:].any(1)
        hard = np.take_along_axis(target, order, axis=1)[:, 3:].any(1)
        values = []
        baseline = archive["fixed8"]
        for key in labels:
            text = archive[key]
            block = np.add.reduceat(text[:, 3:5], np.arange(0, len(ids), BLOCK), axis=0)
            if not np.array_equal(block, billed[key][["reads", "tokens"]].to_numpy()):
                raise ArithmeticError("Wrong fees per block")
            metrics = grades(data, ids, text, baseline, pool, late, hard)
            if key != "fixed8" and metrics[:, -1].sum():
                raise ArithmeticError("Changed common list")
            values.append(metrics)
    p = reduce_articles(labels, data.cluster[ids], late, hard, np.stack(values, 1), costs, base)
    articles = [
        dict(
            panel=job,
            article=i,
            method=key,
            **dict(zip(NUMERIC, map(int, p.counts[i]), strict=True)),
            **dict(zip(METRICS, p.totals[i, h], strict=True)),
        )
        for i in range(len(p.counts))
        for h, key in enumerate(labels)
    ]
    return p, rows, articles


def from_totals(job, labels):
    timing, blocks, _ = clock(job, labels)
    totals = pd.read_csv(RESULTS / "courier_articles.csv")
    v = totals[totals.panel == job]
    a = v.article.nunique()
    if not (
        np.array_equal(v.article, np.repeat(np.arange(a), len(labels)))
        and np.array_equal(v.method, np.tile(labels, a))
    ):
        raise ValueError("Incomplete article times")
    counts = v[list(NUMERIC)].to_numpy().reshape(a, len(labels), -1)
    if np.any(counts != counts[:, :1]) or counts[:, 0, 0].sum() != 10000:
        raise ValueError("Inconsistent article membership")
    return Panel(
        labels,
        counts[:, 0],
        v[list(METRICS)].to_numpy().reshape(a, len(labels), -1),
        np.column_stack([blocks[k].seconds for k in labels]),
        np.array([v["setup"] for v in timing]),
    )


def report(replay=False):
    for job in JOBS:
        verify("COURIER-" + job.upper() + ".sha256")
    labels, primary = registry()
    if replay:
        verify("COURIER-RESULTS.sha256")
        panels = [from_totals(job, labels) for job in JOBS]
    else:
        panels, fees, articles = [], [], []
        for job, data in read():
            p, r, a = panel(job, data, labels)
            panels.append(p)
            fees.extend(r)
            articles.extend(a)
            print(job, p.counts.sum(0), flush=True)
        write("courier_articles", articles)
        write("courier_times", fees)
    tables = {"scores": [], "effects": [], "decision": []}
    for panel_name, group in [
        ("pooled", panels),
        *[(k, [p]) for k, p in zip(JOBS, panels, strict=True)],
    ]:
        rows, fx, decision = conclusion(group, primary)
        for k, r in zip(tables, (rows, fx, [decision]), strict=True):
            tables[k].extend(dict(panel=panel_name, **v) for v in r)
    for k, records in tables.items():
        name = "courier_" + k
        if replay:
            saved = pd.read_csv(RESULTS / (name + ".csv"))
            pd.testing.assert_frame_equal(
                saved, pd.DataFrame(records), rtol=1.0e-10, atol=1.0e-11, check_exact=False
            )
        else:
            write(name, records)
    print(tables["decision"][0], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replay", action="store_true")
    report(p.parse_args().replay)
