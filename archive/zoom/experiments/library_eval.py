"""Which observed gains hold at fixed opening, fixed state, or fixed numerical precision?"""

import argparse
import json
import time

import numpy as np

from src.library_dp import SCALE
from src.library_policy import Answers, search
from src.library_search import LEVELS, order, take

from .common import write
from .library_choice import CONFIG, DEPTH
from .library_flat import flat_path
from .library_report import Evaluation, prefix
from .library_route import SAVE
from .library_scores import Replay, gate, term


def request(p, c, size, lookup, spec, levels=DEPTH, policy=None, tolerance=0.0, block=1):
    if policy is None:
        policy = len(size)
    out = []
    for base in range(0, len(p), 128):
        span = slice(base, base + 128)

        def local(t, idx, start=base):
            return lookup(t, idx + start)

        out.append(
            search(
                p[span],
                c[span],
                size,
                local,
                spec["scale"],
                spec["blend"],
                levels,
                policy,
                tolerance,
                block,
            )
        )
    views = {k: np.vstack([v.views[k] for v in out]) for k in levels}
    return Answers(
        views,
        *(
            np.concatenate([getattr(v, col) for v in out])
            for col in ("utility", "upper", "opened", "touched", "used", "work")
        ),
    )


def receipt(key, task, volume, a, info, reference=None):
    rows = []
    for j, k in enumerate(task):
        observations = a.views[k]
        row = dict(
            label=key,
            width=k,
            **info,
            n=len(a.opened),
            mean=a.opened.mean(),
            p95=np.quantile(a.opened, 0.95),
            full=(a.opened == len(volume)).sum(),
            visited=a.work.mean(),
            fraction=a.work.mean() / sum(volume),
            used=a.used[:, j].mean(),
            mixture=(a.used[:, j] > 1).sum(),
            value=a.utility[:, j].mean() / SCALE,
            gap=a.gap[:, j].mean(),
            worst_gap=a.gap[:, j].max(),
        )
        if reference is not None:
            z = reference.utility[:, j] - a.utility[:, j]
            change = np.any(np.sort(reference.views[k], 1) != np.sort(observations, 1), axis=1)
            row.update(
                changed=change.sum(),
                extra=(z > 0).sum(),
                regret=z.mean() / SCALE,
                worst=z.max() / SCALE,
            )
            if np.any(z < 0) or np.any(a.upper[:, j] < reference.utility[:, j]):
                raise ArithmeticError("Outside predicted interval")
        rows.append(row)
    return rows


def simple(lookup, prob, kind):
    top = prob.argmax(1)
    n, b = prob.shape
    if kind == "top":
        h = np.empty_like(lookup.items[0][0])
        for j in np.unique(top):
            u = np.where(top == j)[0]
            h[u] = lookup.items[j][0][u]
        return h
    out = []
    for t in range(0, n, 128):
        x = np.stack([m[1][t : t + 128] for m in lookup.items], axis=1)
        ids = np.stack([m[0][t : t + 128] for m in lookup.items], axis=1)
        p = prob[t : t + 128]
        if kind == "add":
            x += np.log(p.clip(min=1e-70))[:, :, None]
        elif kind == "mass":
            x -= np.logaddexp.reduce(x, axis=2, keepdims=True)
            x += np.log(p.clip(min=1e-70))[:, :, None]
        elif kind != "score":
            raise ValueError(kind)
        u = len(x)
        addr = order(x.reshape(u, -1), 512)
        out.append(take(ids.reshape(u, -1), addr))
    return np.vstack(out)


def evaluate(part, stress):
    plan = json.loads(CONFIG.read_bytes())
    key = plan["primary"]
    spec = plan[key]
    size, p, c = gate(part, stress)
    task = "library_" + term(part, stress)
    out = Evaluation(part)
    with np.load(flat_path(part, stress)) as h:
        for k, r in h.items():
            out.evaluate(k, prefix(r))
    main = Replay(part, spec["mode"], stress, spec["context"])
    for kind in ("score", "add", "mass", "top"):
        out.evaluate("top1" if kind == "top" else kind, prefix(simple(main, p, kind)))
    rows = []
    table = {}
    aligned = {}
    for name in ("terms_flat", "terms", "static_flat", "static", "dense_flat", "dense"):
        if stress and plan[name]["mode"] == "terms":
            continue
        t = time.perf_counter()
        selected = plan[name]
        lookup = (
            main if name == key else Replay(part, selected["mode"], stress, selected["context"])
        )
        a = request(p, c, size, lookup, selected, LEVELS if name in (key, plan["cheap"]) else DEPTH)
        out.evaluate(name, a.views)
        if name == key:
            reference = a
            hits = {k: out.book.share(a.views[k]) for k in LEVELS}
            for h, k in enumerate(LEVELS):
                table[f"main{k}"] = a.views[k]
                aligned[f"complete{k}"] = hits[k] == 1
                aligned[f"forecast{k}"] = a.utility[:, h] / SCALE
        rows.extend(receipt(name, tuple(a.views), size, a, dict(type="base")))
        print(name, round(time.perf_counter() - t, 3), flush=True)
        if name == plan["cheap"]:
            out.evaluate("cheap_top1", prefix(simple(lookup, p, "top")))
        if name == "dense_flat":
            out.evaluate("drop_flow", request(p, c, size, lookup, spec).views)
        if name != key:
            del lookup, a
    for name, prob, dist, setup, policy in [
        ("top2", p, c, spec, 2),
        ("top4", p, c, spec, 4),
        ("equal", np.ones_like(p) / len(size), c, spec, None),
        ("share", p, c, spec | dict(blend=0.0), None),
        ("uniform_count", p, np.ones_like(c) / 4, spec, None),
        ("first_order", p, np.broadcast_to([1.0, 0.0, 0.0, 0.0], c.shape), spec, None),
    ]:
        a = request(prob, dist, size, main, setup, DEPTH, policy)
        out.evaluate(name, a.views)
        rows.extend(receipt(name, DEPTH, size, a, dict(type="ablation")))
    if stress:
        _, m, r = gate(part, True, net=SAVE / "gate_stress.npz")
        out.evaluate("retuned", request(m, r, size, main, spec).views)
    # This comparator is supplied the source and cannot take part in operational timing.
    oracle = np.eye(len(size))[out.book.title]
    out.evaluate("given", prefix(simple(main, oracle, "top")))
    # Numerical control. Exact directed local scores and label estimator stay frozen.
    analysis = []
    for step in (1, 2, 4, 8, 16, 64, 256, 1024, 4096, 1048576, 0):
        _, val, counts = gate(part, stress, step)
        a = request(val, counts, size, main, spec, DEPTH, "count")
        if step in (1, 4, 16, 256):
            out.evaluate(f"steps{step}", a.views)
        mask = out.book.groups["primary"]
        for k, selected in a.views.items():
            prior = reference.views[k]
            different = np.any(np.sort(prior, axis=1) != np.sort(selected, axis=1), axis=1)
            frac = out.book.share(selected)[mask]
            analysis.append(
                dict(
                    steps=step,
                    k=k,
                    opened=a.opened.mean(),
                    changed=different.sum(),
                    n=len(frac),
                    complete=np.mean(frac == 1),
                    coverage=frac.mean(),
                )
            )
            if step == 0 and not np.array_equal(prior, selected):
                raise ArithmeticError("Exact search mismatch")
    np.savez_compressed(SAVE_TEMP(task), **table, **aligned)
    write(task + "_work", rows)
    write(task + "_grid", analysis)
    out.finish(task, key, extra=(plan["cheap"], "share", "terms" if not stress else "drop_flow"))


def SAVE_TEMP(task):
    from src.data import CACHE

    return CACHE / "library" / (task + "_forecast.npz")


def ceilings(part, stress, broad):
    plan = json.loads(CONFIG.read_bytes())
    settings = plan[plan["primary"]]
    size, p, c = gate(part, stress)
    tag = term(part, stress)
    main = Replay(part, settings["mode"], stress, settings["context"])
    bills = []
    for levels in [DEPTH, (128,), (512,)] if broad else [DEPTH]:
        origin = time.perf_counter()
        reference = request(p, c, size, main, settings, levels)
        start = time.perf_counter()
        print(levels, "reference", round(start - origin, 3), flush=True)
        options = [(1, 0.0, s) for s in ("sum", "step", "count")]
        options.extend([(1, 1.0e-4, "count"), (1, 1.0e-3, "count")])
        if levels == DEPTH:
            options.extend(
                [
                    (2, 0.0, "count"),
                    (4, 0.0, "count"),
                    (1, 1.0e-4, "sum"),
                    (1, 1.0e-3, "sum"),
                    (1, 0.01, "count"),
                ]
            )
        for block, tol, rule in options:
            t = time.perf_counter()
            a = request(p, c, size, main, settings, levels, rule, tol, block)
            t = time.perf_counter() - t
            if a.gap.max() > tol or (
                tol == 0 and any(not np.array_equal(a.views[k], reference.views[k]) for k in levels)
            ):
                raise ArithmeticError("Invalid stop")
            meta = dict(block=block, tolerance=tol, cached=t, reference=start - origin)
            row = receipt(rule, levels, size, a, meta, reference)
            bills.extend(row)
            print(levels, rule, tol, block, round(t, 3), round(a.opened.mean(), 3), flush=True)
    write(f"library_{tag}_bounds", bills)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("val", "test"))
    p.add_argument("--masked", action="store_true")
    p.add_argument("--wide", action="store_true")
    p.add_argument("--bounds", action="store_true")
    args = p.parse_args()
    if args.bounds:
        ceilings(args.part, args.masked, args.wide)
    else:
        evaluate(args.part, args.masked)
