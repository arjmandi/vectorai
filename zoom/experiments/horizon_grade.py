"""Seal and verify the full evaluation before using a human answer label."""

import csv
import gzip
import io
from time import perf_counter

import mlx.core as mx
import numpy as np

from src.folio_data import ROOT, digest
from src.folio_run import table
from src.folio_score import labels
from src.horizon_check import check
from src.horizon_menu import ALIASES
from src.horizon_policies import COUNT, cap, ordered, pooled, profile, score
from src.horizon_report import grade_article, movement, prices, timed, transitions
from src.horizon_run import reader_models
from src.horizon_stats import primary
from src.horizon_store import read
from src.match_score import pooled as local_totals
from src.velocity_apply import budgets
from src.velocity_fit import PLANS
from src.velocity_window import LIVE

from .horizon_trial import sequence, verify_files
from .velocity_one import read_tails, training
from .velocity_select import load_models
from .velocity_select import profile as readouts

RESULTS = ROOT / "results"


def verify_table(name, rows, folder=RESULTS):
    with (folder / f"folio_horizon_{name}.csv").open() as f:
        expected = list(csv.DictReader(f))
    if expected != [{k: str(v) for k, v in row.items()} for row in rows]:
        raise ArithmeticError("Changed " + name)


def inputs(models):
    panel = []
    receipts = []
    summary = []
    services = []
    seen = set()
    for ref, short in sequence("verify", 0):
        x, arrays, receipt = read(ref, short)
        calls, q, parity, live, local = check(x, arrays, ref, models)
        receipts.append(receipt)
        code = f"{ref.article:03d}"
        summary.append(dict(code=code, **parity))
        services.extend(dict(code=code, **v) for v in live)
        ids = ref.labels()
        if seen.intersection(ids) or len(set(ids)) != len(ids) or len(ids) != len(q.length):
            raise ValueError("Repeated or missing question identifier")
        seen.update(ids)
        panel.append((x, calls, q, live, local, ids))
    if len(seen) != 1552 or len(panel) != 86 or len(services) != 344:
        raise ArithmeticError("Incomplete panel")
    for tag, rows in zip(
        ("inventory", "checks", "service"), (receipts, summary, services), strict=True
    ):
        verify_table(tag, rows)
    return panel, seen


def grade(panel, truth, gates, offline, additional, verbose=False):
    items = []
    all_calls = []
    motions = []
    errors = []
    bounds = []
    policies = []
    limits = []
    for x, calls, q, live, local, ids in panel:
        gold, flat = np.array([truth[k] for k in ids], int).T
        hard = flat.astype(bool)
        items.extend(grade_article(x, calls, q, live, truth, ids))
        motions.extend(transitions(q.number, calls, gold, hard))
        errors.extend(local)
        bounds.extend(x["audit"])
        all_calls.extend(x["calls"])
        limits.extend(cap(q, offline))
        sim = score(q, gold, hard, gates, offline, additional)
        for tag in ALIASES[1:]:
            spec = next(r for r in live if r["name"] == tag)
            mode = next(z for z in LIVE if z.name == tag)
            forecast = next(
                z
                for z in sim
                if z["method"] == mode.method
                and z["risk"] == mode.risk
                and z["kind"] == "row_" + mode.kind + "_half"
            )
            record = next(t for t in items if t["name"] == tag and t["article"] == q.number)
            for k in ("exits", "depth", "correct", "hard_correct"):
                if record[k] != forecast[k]:
                    raise ArithmeticError("Replay does not match delivered predictions")
            if forecast["ops"] < spec["mac"]:
                raise ArithmeticError("Futile readout unexpectedly cheaper")
        policies.extend(sim)
        if verbose and (q.number % 10 == 0 or q.number == len(panel) - 1):
            print("graded", q.number, len(policies), flush=True)
    stats, edges = pooled(policies, len(panel))
    benchmarks, compare = timed(items, all_calls, edges)
    costs, competitors = prices(items, benchmarks)
    if len(stats) != COUNT or len(benchmarks) != 32:
        raise ArithmeticError("Check menu sizes")
    return dict(
        frames=items,
        summary=benchmarks,
        local=errors,
        heads=local_totals(errors),
        bounds=bounds,
        moves=motions,
        levels=movement(motions),
        prices=costs,
        competition=competitors,
        policy=stats,
        static=compare,
        caps=limits,
    ), policies


def compressed(items, path):
    text = io.StringIO(newline="")
    spool = csv.DictWriter(text, fieldnames=items[0].keys(), lineterminator="\n")
    spool.writeheader()
    spool.writerows(items)
    payload = text.getvalue().encode()
    binary = gzip.compress(payload, compresslevel=6, mtime=0)
    if gzip.decompress(binary) != payload:
        raise ArithmeticError("Corrupt numerical archive")
    path.write_bytes(binary)
    if digest(path.read_bytes()) != digest(binary):
        raise ArithmeticError("Archive changed")
    return dict(
        rows=len(items), bytes=len(binary), uncompressed=len(payload), sha256=digest(binary)
    )


def setup_summary(models, data):
    sizes = data["sizes"].nbytes
    out = []
    for name, (spec, gates, tail) in models.items():
        parameters = sum(g.elements for g in gates)
        kept = sum(
            (
                0
                if g.model is None
                else g.model.intercept.nbytes + sum(a.nbytes for a in g.model.weight)
            )
            for g in gates
        )
        k = f"{spec.method}_{spec.kind}_{round(100 * spec.risk)}"
        out.append(
            dict(
                name=name,
                parameters=parameters,
                weights=kept,
                scales=8 * len(gates),
                calibration=sizes + data[k].nbytes,
                finite_events=len(tail.scores),
                shared=kept + 8 * len(gates) + sizes + data[k].nbytes,
            )
        )
    return out


def main():
    mx.set_default_device(mx.cpu)
    verify_files("verify")
    gates, events = load_models()
    data = read_tails()
    models = reader_models(gates, data)
    panel, seen = inputs(models)
    print("verified", len(panel), len(seen), flush=True)
    truth = labels("dev")
    if set(truth) != seen:
        raise ValueError("Unmatched questions")
    start = perf_counter()
    tables, policies = grade(panel, truth, gates, budgets(events), ordered(data), True)
    fixed = [r for r in policies if r["kind"] == "stop"]
    if len(fixed) != len(panel) * (2 + 8 * len(PLANS)):
        raise ArithmeticError("Incomplete static comparisons")
    effects, mixture, more = primary(tables["frames"], fixed, len(panel))
    dev = [r[2] for r in panel]
    shift = (
        profile(training(48, 59), "tune")
        + profile(training(59, 118), "calibrate")
        + profile(dev, "dev")
    )
    projection = readouts("dev", dev, gates)
    stored = compressed(policies, RESULTS / "folio_horizon_replay.csv.gz")
    tables.update(
        shift=shift,
        readouts=projection,
        contrasts=effects,
        mixtures=mixture,
        intervals=more,
        shared=setup_summary(models, data),
        archive=[stored],
    )
    for tag, rows in tables.items():
        table("horizon_" + tag, rows)
    print("complete", len(tables), len(policies), round(perf_counter() - start, 3), flush=True)


if __name__ == "__main__":
    main()
