"""Verify live outputs, paired time differences and the actual cheapest eligible workflows."""

import hashlib
import sys
from collections import Counter

import numpy as np
import orjson
import pandas as pd

from src.alter import records
from src.data import RESULTS
from src.fact_labels import match_triples
from src.fact_metrics import answer, grade
from src.follow import locations, views
from src.twowiki import separated

from .alter_run import stream as original
from .common import write
from .intent_run import stream as edited
from .second_clock import MAIN, SPECS, policies, stream, workload

METRICS = ("em", "f1", "aligned", "both", "empty")
SEED = 311975


def field(v, truth, table, labels, required):
    slots = locations(v, table)
    em, f1 = grade(answer(v[0]), answer(truth))[:2]
    all_positions = bool(slots) and all(
        (j, a, b) in labels.get(role, ()) for role, spans in slots.items() for j, a, b, x in spans
    )
    if required:
        all_positions &= {t for t, r in slots} == required
    return (em, f1, int(all_positions), int(em and all_positions), int(not v[0]))


def archive(pick):
    result = {}
    for i, (before, after) in enumerate(
        zip(original("clean", "flow"), edited("adver", "flow"), strict=True)
    ):
        if i not in pick:
            continue
        result[i] = {"fixed.first": before, "fixed.fresh": after[0], "fixed.reuse": after[1]}
    return result


def evaluate(tag, runs):
    idx, _, _ = workload(tag)
    annotations = records("clean")
    second = records("adver")
    archive_ = archive(set(idx))
    names = [k + "." + p for k in SPECS for p in ("first", *policies(k))]
    panels = []
    digests = {}
    audits = []
    for run, row in enumerate(runs.itertuples()):
        checksum = hashlib.sha256()
        results = {n: [] for n in names}
        drift = Counter()
        for i, (pick, answers) in zip(idx, stream(tag, run), strict=True):
            if pick != i or set(answers) != set(names):
                raise ArithmeticError("Lost index")
            checksum.update(orjson.dumps((pick, answers)) + b"\n")
            ref = annotations[i]
            q, key = separated(ref)
            q2, _ = separated(second[i])
            table = views(q)
            if table != views(q2):
                raise ArithmeticError("Source changed")
            targets = {t for t, j in key}
            labels, *_ = match_triples(table, key, ref["evidences"])
            for name, v in answers.items():
                first = name.endswith(".first")
                truth = (ref if first else second[i])["answer"]
                results[name].append(field(v, truth, table, labels, targets if first else None))
                digest = hashlib.sha256(orjson.dumps(v)).digest()
                drift[name, "repeat"] += int(digests.setdefault((i, name), digest) != digest)
                if name in archive_[pick]:
                    old = archive_[pick][name]
                    drift[name, "archive"] += int(old != v)
                    drift[name, "text"] += int(old[0] != v[0])
        if checksum.hexdigest() != row.sha256 or len(idx) != row.n:
            raise ArithmeticError("Prediction hash mismatch")
        panels.append({k: np.asarray(v, dtype="f") for k, v in results.items()})
        for name in names:
            tracked = name in archive_[idx[0]]
            audits.append(
                dict(
                    run=run,
                    arm=name,
                    n=len(idx),
                    repeat=drift[name, "repeat"],
                    archive=drift[name, "archive"] if tracked else None,
                    text=drift[name, "text"] if tracked else None,
                )
            )
    return {k: np.stack([p[k] for p in panels]) for k in names}, audits


def eligible(before, after, reference, allowance=0.01):
    """Both turns need EM, F1 and nonempty aligned evidence within the declared tolerance."""
    return all(
        a + allowance + 1e-12 >= b
        for q, g in zip((before, after), reference, strict=True)
        for a, b in zip(q[:3], g[:3], strict=True)
    )


def summaries(panels, blocks, load):
    def one(name):
        return panels[name].astype("d").mean((0, 1))

    gold = one("fixed.first"), one(MAIN)
    profiles = {}
    for (name, stage), m in blocks.groupby(["name", "method"]):
        profiles[name, stage] = m.sort_values(["run", "block"])
    scores = []
    curves = {}
    for name in SPECS:
        first = profiles[name, "first"]
        save = profiles[name, "save"]
        before = one(name + ".first")
        for stage in policies(name):
            method = name + "." + stage
            after = one(method)
            part = profiles[name, stage]
            t = float(load.loc[name, "seconds"])

            def values(table, var):
                return table.groupby("block")[var].mean().to_numpy()

            start = values(first, "seconds")
            storing = values(save, "seconds") * int(stage != "fresh")
            follow = values(part, "seconds")
            total = start + storing + follow
            n = float(values(first, "n").sum())
            if values(part, "n").sum() != n or n != panels[method].shape[1]:
                raise ValueError("Wrong service charges")
            curves[method] = dict(warm=follow, pair=total, cold=total + t / len(total))
            scores.append(
                dict(
                    arm=method,
                    n=int(n),
                    passes=first.run.nunique(),
                    setup=t,
                    first=start.sum(),
                    save=storing.sum(),
                    warm=follow.sum(),
                    pair=total.sum(),
                    cold=total.sum() + t,
                    saved=int(values(save, "saved").sum()) if stage != "fresh" else 0,
                    hits=int(values(part, "hits").sum()),
                    prior_writes=values(first, "writes").sum(),
                    writes=values(part, "writes").sum(),
                    prior_tokens=values(first, "tokens").sum(),
                    tokens=values(part, "tokens").sum(),
                    fields=values(first, "fields").sum() + values(part, "fields").sum(),
                    encoded=values(first, "encoded").sum() + values(part, "encoded").sum(),
                    replies=values(first, "bytes").sum() + values(part, "bytes").sum(),
                    sufficient=int(eligible(before, after, gold)),
                    strict=int(eligible(before, after, gold, 0)),
                    **{"first_" + k: x for k, x in zip(METRICS, before, strict=True)},
                    **dict(zip(METRICS, after, strict=True)),
                )
            )
    return scores, curves


def intervals(scores, curves, draws=5000):
    out = []
    n = len(curves[MAIN]["warm"])
    idx = np.random.default_rng(SEED).integers(n, size=(draws, n))
    for k in ("warm", "pair", "cold"):
        table = {name: v[k] for name, v in curves.items()}
        totals = {name: v.sum() for name, v in table.items()}
        costs = {name: v[idx].sum(1) for name, v in table.items()}
        for rule in (
            "sufficient",
            "strict",
            "fresh",
            "all",
            "closest",
            "local",
            "fresh_sufficient",
        ):
            contenders = [
                r["arm"]
                for r in scores
                if (
                    rule == "all"
                    or (rule in ("strict", "sufficient") and r[rule])
                    or (rule == "fresh" and r["arm"].endswith(".fresh"))
                    or (rule == "closest" and r["arm"] != MAIN and r["sufficient"])
                    or (
                        rule == "local"
                        and r["arm"].split(".")[0] in ("direct", "simple", "point")
                        and r["sufficient"]
                    )
                    or (
                        rule == "fresh_sufficient"
                        and r["arm"].endswith(".fresh")
                        and r["sufficient"]
                    )
                )
            ]
            if not contenders:
                continue
            winner = min(contenders, key=lambda a: totals[a])
            reference = np.min([costs[v] for v in contenders], axis=0)
            for name in ("fixed.fresh", "direct.reuse", MAIN):
                a, b = np.quantile(reference / costs[name], [0.025, 0.975])
                out.append(
                    dict(
                        bill=k,
                        policy=name,
                        comparison=rule,
                        best=winner,
                        n=len(contenders),
                        time=totals[name],
                        base=totals[winner],
                        ratio=totals[winner] / totals[name],
                        lo=a,
                        hi=b,
                        blocks=n,
                        seed=SEED,
                        draws=draws,
                    )
                )
        for name, other in (
            ("fixed.fresh", MAIN),
            ("direct.fresh", "direct.reuse"),
            ("direct.reuse", MAIN),
            ("fixed.single", MAIN),
            ("short.fresh", "short.reuse"),
            ("pair.fresh", "pair.reuse"),
            ("source.fresh", "source.reuse"),
        ):
            a, b = np.quantile(costs[name] / costs[other], [0.025, 0.975])
            out.append(
                dict(
                    bill=k,
                    policy=other,
                    comparison="paired",
                    best=name,
                    n=1,
                    time=totals[other],
                    base=totals[name],
                    ratio=totals[name] / totals[other],
                    lo=a,
                    hi=b,
                    blocks=n,
                    seed=SEED,
                    draws=draws,
                )
            )
    return out


def main(label):
    root = f"second_{label}_"

    def frame(s):
        return pd.read_csv(RESULTS / (root + s + ".csv"))

    logs = frame("runs")
    if len(logs) != (2 if label == "test" else 1):
        raise ValueError("Check repetitions")
    panels, checks = evaluate(label, logs)
    reports, curves = summaries(panels, frame("blocks"), frame("load").set_index("name"))
    table = intervals(reports, curves)
    write(root + "clock", reports)
    write(root + "verification", checks)
    write(root + "effects", table)
    np.savez_compressed(RESULTS / (root + "live.npz"), **panels)
    print(
        pd.DataFrame(reports)[
            [
                "arm",
                "first",
                "warm",
                "cold",
                "hits",
                "first_em",
                "em",
                "f1",
                "aligned",
                "sufficient",
            ]
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1])
