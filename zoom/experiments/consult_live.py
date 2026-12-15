"""One matched service trial. Each policy starts from question strings, each index is charged."""

import argparse
import hashlib
import json
import resource

import mlx.core as mx
import numpy as np
import pandas as pd

from src import stitch
from src.consult_reader import Panel
from src.data import CACHE, OUT, RESULTS, squad
from src.lens import Reader

from . import queue_live as old
from .common import score, write
from .consult_fit import DECISION, FOLDER, RANKING, model_file, models
from .lens_live import summarize, sync
from .live import population

SMALL = FOLDER / "trained_9.safetensors"
CHARGES = ("inspect", "short", "short_tokens", "small_padded", "kept", "switched")
FROZEN = OUT / "consult_live.json"


def accesses(c):
    mode = c["mode"]
    if mode == "fixed":
        return c["id"] >= 5, 1 <= c["id"] <= 4, ()
    if mode == "threshold":
        return c["offer"] or c["id"] >= 5, c["id"] <= 4, ()
    if mode == "large":
        return False, True, ("base",)
    if mode == "direct":
        return True, True, ("base",)
    if mode == "paid":
        return True, True, ("after",)
    if mode in ("option", "expected"):
        return True, True, ("base", "after", mode)
    raise ValueError(mode)


def plan():
    first = old.plans()
    legacy = json.loads((OUT / "lens.json").read_text())
    for label in ("fixed1", "fixed2", "fixed4"):
        first[label] = dict(kind="direct", old=legacy[label])
    previous = pd.read_csv(RESULTS / "queue_live.csv").sort_values("seconds")
    ref = previous[previous.method == "fixed8"].iloc[0]
    prior = [
        "fixed1",
        "fixed2",
        "fixed4",
        "fixed8",
        "direct_0.015",
        "mixed_0.015",
        "fixed1r",
        "dflow_96",
        "single_96",
    ]
    for gap in (0, 0.01):
        allowed = previous[(previous.f1 >= ref.f1 - gap) & (previous.hit >= ref.hit - gap)]
        prior.extend(allowed.method.iloc[:2])
    out = {k: first[k] for k in prior}
    saved = json.loads(DECISION.read_text())
    assert hashlib.sha256(SMALL.read_bytes()).hexdigest() == saved["digest"]
    options = {k: v for k, _, v in saved["specs"]}
    keep = [f"fixed_{i}" for i in (0, 1, 2, 3, 4, 5, 6, 7, 8)]
    keep.extend([v["key"] for v in saved["leaders"].values()])
    keep.extend(
        [f"{tag}_{i}" for tag in ("large", "direct", "paid", "option", "expected") for i in (3, 7)]
    )
    for key in dict.fromkeys(keep):
        cfg = options[key]
        kind = "stitch" if accesses(cfg)[0] else "single"
        out["try_" + key] = dict(kind=kind, consult=cfg)
    FROZEN.write_text(json.dumps(out, indent=2) + "\n")
    print("Selected", len(out), "policies.", flush=True)


def initialize(name, docs, plans):
    bundles = old.prepare(name, docs, {k: v for k, v in plans.items() if "consult" not in v})
    info = pd.read_csv(RESULTS / f"{name}_setup.csv").set_index("kind")
    origin = bundles["single"][0]
    start = sync()
    upper = stitch.Upper(SMALL)
    policies = models()
    weights = json.loads(RANKING.read_text())
    t1 = sync()
    path = CACHE / (name + "_index_stitch")
    size = stitch.write(path, origin.encoder, origin.head, upper, docs)
    t2 = sync()
    reader = Reader(path, origin.encoder, origin.model, origin.head, origin.rules)
    memory = stitch.load(path, reader.docs)
    t3 = sync()
    assert docs == list(reader.pages)
    assert np.array_equal(origin.docs.token, reader.docs.token)
    info.loc["stitch"] = info.loc["single"]
    info.loc["stitch", ["bytes", "write", "reload", "load_secondary", "policy_bytes"]] = (
        size,
        t2 - t1,
        t3 - t2,
        t1 - start,
        sum(model_file(k).stat().st_size for k in policies),
    )
    info.loc["stitch", "fixed"] += SMALL.stat().st_size
    info.to_csv(RESULTS / f"{name}_setup.csv")
    active = {}
    manifest = []
    for key, c in plans.items():
        kind = c["kind"]
        shared = int(info.loc[kind, "fixed"])
        if "consult" in c:
            need, deep, components = accesses(c["consult"])
            shared += sum(model_file(k).stat().st_size for k in components)
            if not deep:
                shared -= (CACHE / "reader" / "model.safetensors").stat().st_size
            active[key] = (
                Panel(reader, upper, memory, policies, weights)
                if need
                else Panel(origin, None, None, policies, weights)
            )
        else:
            active[key] = bundles[kind]
            if "option" not in c and "old" not in c:
                shared += int(info.loc[kind, "policy_bytes"])
        manifest.append(
            dict(method=key, kind=kind, shared=shared, settings=json.dumps(c, sort_keys=True))
        )
    write(name + "_plan", manifest)
    return active


def serve(bundle, qs, cfg, batch, profile):
    if "consult" not in cfg:
        out, charges = old.serve(bundle, qs, cfg, batch, profile)
        return out, dict(**charges, **dict.fromkeys(CHARGES, 0))
    ticks = [sync()]
    timing = dict.fromkeys(old.STAGES, 0.0)

    def mark(name):
        ticks.append(sync())
        timing[name] += ticks[-1] - ticks[-2]

    out, extra = bundle.serve(qs, cfg["consult"], batch, mark if profile else None)
    elapsed = sync() - ticks[0]
    return out, dict(
        seconds=elapsed,
        reads=sum(v.visits for v in out),
        tokens=sum(v.tokens for v in out),
        padded=-1,
        **timing,
        **extra,
    )


def run(name, split, amount, block, batch, profile):
    s = squad(split)
    rows = population(s)
    if not 0 < amount <= len(rows) - 16:
        raise ValueError("Too many duplicate inputs")
    p = json.loads(FROZEN.read_text())
    services = initialize(name, s.docs, p)
    for k in services:
        serve(services[k], [s.queries[j] for j in rows[-16:]], p[k], batch, False)
    rng = np.random.default_rng(4113)
    books = {k: [] for k in p}
    events = []
    start = sync()
    for lo in range(0, amount, block):
        part = rows[lo : min(amount, lo + block)]
        qs = [s.queries[j] for j in part]
        for order, key in enumerate(rng.permutation(list(p)).tolist()):
            z, spent = serve(services[key], qs, p[key], batch, profile)
            events.append(dict(method=key, block=lo // block, order=order, n=len(part), **spent))
            for i, a in zip(part, z, strict=True):
                assert a.answer and s.docs[a.passage][a.left : a.right] == a.answer
                em, f1 = score(a.answer, s.refs[i])
                hit = int(s.labels[i] == a.passage)
                books[key].append(
                    [
                        i,
                        a.passage,
                        a.left,
                        a.right,
                        em,
                        f1,
                        hit,
                        hit * f1,
                        a.visits,
                        a.tokens,
                        a.rank,
                        int(a.level == "pointer" and a.visits == 0),
                        int(a.level == "probe"),
                    ]
                )
        if lo % (4 * block) == 0 or lo + len(part) == amount:
            print(
                name,
                lo + len(part),
                amount,
                round(sync() - start, 1),
                mx.get_peak_memory(),
                flush=True,
            )
            write(name + "_events", events)
    write(
        name + "_runtime",
        [
            dict(
                split=split,
                requests=amount,
                warmup=16,
                block=block,
                batch=batch,
                profile=profile,
                host=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                gpu=mx.get_peak_memory(),
                elapsed=sync() - start,
            )
        ],
    )
    np.savez_compressed(
        RESULTS / f"{name}.npz", **{k: np.asarray(v, "d") for k, v in books.items()}
    )
    report(name, split)


def report(name, split):
    summarize(name, split)
    path = RESULTS / f"{name}.csv"
    a = pd.read_csv(path)
    events = pd.read_csv(RESULTS / f"{name}_events.csv")
    plan = pd.read_csv(RESULTS / f"{name}_plan.csv")
    stages = events.groupby("method")[list(old.STAGES) + list(CHARGES)].sum().reset_index()
    stages.to_csv(RESULTS / f"{name}_stages.csv", index=False)
    for k in CHARGES:
        stages[k] = stages[k] / a.n.iloc[0]
    a = a.merge(stages[["method", *CHARGES]], on="method")
    a = a.merge(plan[["method", "shared"]], on="method")
    base = a[a.method == "fixed8"].iloc[0]
    a["floor"] = np.minimum(a.f1 - base.f1, a.hit - base.hit)
    a.to_csv(path, index=False)
    diff = pd.read_csv(RESULTS / f"{name}_diff.csv")
    criteria = []
    for tol in (0, 0.01):
        for parent, pool in [
            ("old", ~a.method.str.startswith("try_")),
            ("direct", ~a.method.str.startswith(("try_paid_", "try_option_", "try_expected_"))),
            ("all", a.method != "fixed8"),
        ]:
            ok = a[pool & (a.floor >= -tol)].sort_values("seconds")
            if not len(ok):
                continue
            best = ok.iloc[0]
            for k in a.itertuples():
                if k.method == best.method:
                    ratio, lo, hi = 1.0, 1.0, 1.0
                else:
                    d = diff[(diff.method == k.method) & (diff.baseline == best.method)].iloc[0]
                    ratio, lo, hi = d.ratio, d.lo, d.hi
                criteria.append(
                    dict(
                        family=parent,
                        tolerance=tol,
                        method=k.method,
                        passes=k.floor >= -tol,
                        baseline=best.method,
                        ratio=ratio,
                        low=lo,
                        high=hi,
                        seconds=k.seconds,
                        vs8=base.seconds / k.seconds,
                        f1=k.f1,
                        hit=k.hit,
                    )
                )
    write(name + "_decisions", criteria)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plan", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--name", default="consult_live")
    p.add_argument("--split", default="test", choices=("test", "tune", "adv"))
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--profile", action="store_true")
    a = p.parse_args()
    if a.plan:
        plan()
    elif a.report:
        report(a.name, a.split)
    else:
        run(a.name, a.split, a.n, a.block, a.batch, a.profile)
