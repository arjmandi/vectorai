"""Allot word caps with and without estimates of where the final evidence will arrive."""

import argparse
import json
import time

import numpy as np

from src.allotment import invoice
from src.opening import first, integrated

from .allot_select import CAPS, POLICY, Session, serve
from .common import write
from .hop_data import titles
from .race_panel import READERS, reference, summarize

SET = (
    "selected",
    "direct",
    "match_density",
    "match_next",
    "match_lock",
    "match_fresh",
    "match_round",
    "protected",
    "protected_2048",
    "prefix",
    "upper",
    "upper_lock",
    "prior",
    "prior_free",
    "calibrated",
    "reviewed",
    "reviewed_blend",
    "quarter",
    "ceiling",
    "equal_price",
)


def variants(s, config):
    for name, p in config.items():
        yield name, 32, 4096, True, s.policy(p)
    policy = config["selected"]
    z = s.gain(policy["source"], policy["share"])
    for kind in ("next", "density", "lock", "fresh", "round", "later", "early"):
        yield "match_" + kind, 32, 4096, kind not in ("fresh", "round"), serve(s.cost, z, kind)
    for k in (1, 8, 16, 64, 256):
        yield "block_" + str(k), k, 4096, True, s.policy(policy, block=k)
    for floor in (0, 128):
        yield "floor_" + str(floor), 32, 4096, True, s.policy(policy, anchor=floor)
    yield "ceiling", 32, 2048, True, s.policy(policy, limit=2048)
    for limit in (4096, 2048):
        out = [first(s.cost[i : i + 32], z[i : i + 32], CAPS, limit) for i in range(0, s.n, 32)]
        yield (
            ("protected" if limit == 4096 else "protected_2048"),
            32,
            limit,
            True,
            np.concatenate(out),
        )
    for name, alpha in (("cost", 0.0), ("equal_price", 1.0), ("rank", 0.5)):
        inc = np.arange(1, z.shape[1] + 1) ** (-alpha)
        v = np.broadcast_to((inc / inc.sum()).cumsum(), z.shape)
        yield name, 32, 4096, True, serve(s.cost, v, "pooled")
    uniform = (s.supply[:, :, None] <= np.array(CAPS)).sum(1)
    yield "prefix", 32, 4096, True, uniform
    truth = s.gain("oracle", 0.5)
    for name, plan in (("upper", "fresh"), ("upper_lock", "lock"), ("upper_pool", "pooled")):
        yield name, 32, 4096, plan != "fresh", serve(s.cost, truth, plan)


def diagnostics(s, config):
    p = config["selected"]
    v = s.gain(p["source"], p["share"])
    actual = s.gain("oracle", p["share"])
    for a in range(0, s.n, 32):
        n = min(s.n - a, 32)
        i = slice(a, a + n)
        for forecast in ("selected", "direct", "oracle"):
            u = (
                v
                if forecast == "selected"
                else s.gain("oracle", 0.5)
                if forecast == "oracle"
                else s.gain(config["direct"]["source"], config["direct"]["share"])
            )
            for horizon in (0.0, 512.0, 1024.0):
                recorded = {}
                for name in ("next", "density", "pooled"):
                    t = time.perf_counter()
                    pred, items, chunks = integrated(s.cost[i], u[i], u[i], 256, name, horizon)
                    elapsed = time.perf_counter() - t
                    real = (
                        actual
                        if forecast == "selected"
                        else s.gain(
                            "oracle", 0.5 if forecast == "oracle" else config["direct"]["share"]
                        )
                    )
                    observed, _, _ = integrated(s.cost[i], u[i], real[i], 256, name, horizon)
                    recorded[name] = dict(
                        book=s.d.j,
                        start=a,
                        n=n,
                        source=forecast,
                        plan=name,
                        horizon=horizon,
                        items=items,
                        chunks=chunks,
                        expected=pred,
                        actual=observed,
                        seconds=elapsed,
                    )
                if recorded["pooled"]["expected"] + 1.0e-10 < max(
                    x["expected"] for x in recorded.values()
                ):
                    raise ArithmeticError("Incorrect pooled objective")
                yield from recorded.values()


def score(s, named):
    name, block, limit, locked, depth = named
    lost = np.maximum(0, -np.diff(depth, axis=1, prepend=0))
    spend = invoice(depth, s.cost)
    if locked and lost.any():
        raise ArithmeticError("Retraction")
    if (spend > limit).any():
        raise ArithmeticError("Per-request cap")
    work = []
    for a in range(0, s.n, block):
        part = spend[a : a + block]
        used = part.sum(0)
        if (used > np.array(CAPS) * len(part)).any():
            raise ArithmeticError("Block cap")
        for r, b in enumerate(CAPS):
            work.append(
                dict(
                    book=s.d.j,
                    method=name,
                    start=a,
                    block=block,
                    n=len(part),
                    cap=b,
                    limit=limit,
                    words=int(used[r]),
                    max_word=int(part[:, r].max()),
                    empty=int((part[:, r] == 0).sum()),
                    lost=lost[a : a + block, r].sum(),
                    overflow=int((part[:, r] > b).sum()),
                    repeated=int((part[:, r] > (b * 2)).sum()),
                )
            )
    actual = np.pad(s.actual, ((0, 0), (1, 0), (0, 0)))
    read = actual[np.arange(s.n)[:, None], depth]
    rows = []
    for sub, mask in s.d.subsets.items():
        if not mask.any():
            continue
        eligible = s.d.meta.aligned & ((s.d.j != 37) or (sub == "corrected"))
        c, f = (read * eligible[:, None, None])[mask].mean(0).T
        values = dict(
            complete=c,
            fraction=f,
            words=spend[mask].mean(0),
            empty=(spend[mask] == 0).mean(0),
            lost=lost[mask].mean(0),
            shown=depth[mask].mean(0),
        )
        for k, b in enumerate((*CAPS, 0)):
            item = {key: (val[k] if b else val.mean()) for key, val in values.items()}
            rows.append(
                dict(
                    book=s.d.j,
                    mode="batch",
                    method=name,
                    n=int(mask.sum()),
                    cap=b,
                    subset=sub,
                    **item,
                    reward=item["complete"] + 0.5 * item["fraction"],
                )
            )
    return rows, work


def contrasts(mode, sub, cap):
    assert mode == "batch"
    for m in ("selected", "protected", "match_lock", "match_fresh"):
        if m not in ("selected", "protected") and (sub != "primary" or cap not in (0, 1024)):
            continue
        for other in SET:
            yield m, other
        if sub == "primary" and cap in (0, 1024) and m == "selected":
            for a in (
                "model_gain",
                "model_mass",
                "model_cdf",
                "model_posterior",
                "model_raw",
                "plan_next",
                "plan_early",
                "plan_later",
                "block_1",
                "block_8",
                "block_64",
                "block_256",
                "floor_0",
                "floor_128",
                "upper_pool",
            ):
                yield m, a


def controls(part):
    a = reference(part, names=READERS)
    c = reference(part, "race_correction", ["selected"])
    panel = a[
        (
            (a["mode"] == "nested")
            & a.method.isin(["full", "full_large", "quarter_blend", "full_blend"])
        )
        | ((a["mode"] == "independent") & (a.method == "full"))
    ].copy()
    panel["method"] = np.where(
        panel["mode"] == "independent",
        "prior_free",
        panel.method.map(
            {
                "full": "prior",
                "full_large": "reviewed",
                "quarter_blend": "quarter",
                "full_blend": "reviewed_blend",
            }
        ),
    )
    b = c[c["mode"] == "nested"].copy()
    b["method"] = "calibrated"
    b["mode"] = panel["mode"] = "batch"
    return [panel, b]


def run(part):
    locked = json.loads(POLICY.read_bytes())
    all_rows = []
    work = []
    logs = []
    for j in titles(part if part != "pilot" else "val"):
        s = Session(j)
        for a in variants(s, locked):
            rows, fees = score(s, a)
            all_rows.extend(rows)
            work.extend(fees)
        logs.extend(diagnostics(s, locked))
        print(j, len(all_rows), len(work), flush=True)
        if part == "pilot":
            return
    tag = "allot_" + part
    write(tag + "_work", work)
    write(tag + "_continuous", logs)
    r = summarize(all_rows, tag, contrasts, controls(part))
    print(
        r[(r.subset == "primary") & (r.cap == 0)]
        .sort_values("reward", ascending=False)
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["pilot", "val", "test"])
    run(p.parse_args().part)
