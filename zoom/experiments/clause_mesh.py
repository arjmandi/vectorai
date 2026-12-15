"""Solver precision at fixed semantic levels. Charge the complete stopping procedure."""

import sys
import time

import numpy as np

from experiments.clause_calibrate import DEST, outfile
from experiments.clause_inference import write
from experiments.clause_views import details, stats
from src.anchor_views import conditional
from src.claim_anchor import prices
from src.claim_field import euler, ordered
from src.claim_mask import Requirements, gap_best
from src.clause_data import read
from src.show_evidence import CAPS, solve_chain

LEVELS = CAPS["word"]
SIZES = (1, 2, 4, 8, 16, 64, 256, 4096, 1048576, 4294967296)
TOLERANCE = 0.001


def direct(law):
    return gap_best(law.p, law.q, law.cost, LEVELS)


def check(law, size, z):
    t0 = time.perf_counter()
    if size == 0:
        approx, epsilon, resets = law, 0.0, 0
    else:
        approx, epsilon, resets = euler(law, size)
    t1 = time.perf_counter()
    best = direct(approx)
    t2 = time.perf_counter()
    if size:
        lower, upper = ordered(law, approx)
        high = np.exp(direct(upper).log_mass)
        low = np.exp(lower.evidence(best.shown))
        bound = np.minimum(1.0, np.maximum(0.0, high - low) / z)
        coupling = min(1.0, 2 * epsilon / z)
    else:
        bound, coupling = np.zeros(len(LEVELS)), 0.0
    t3 = time.perf_counter()
    large = solve_chain(approx.p, approx.q, approx.cost, LEVELS, "chain_reverse")
    t4 = time.perf_counter()
    price = prices(approx)[0].display(LEVELS)
    t5 = time.perf_counter()
    timing = dict(mesh=t1 - t0, hard=t2 - t1, verify=t3 - t2, back=t4 - t3, price=t5 - t4)
    return dict(fresh=best.shown, reverse=large, price=price), bound, coupling, resets, timing


def evaluate(law):
    z = -np.expm1(np.log1p(-law.p).sum())
    if not z > 0:
        raise ValueError("Degenerate requirement")
    baseline = direct(law)
    optimal = conditional(law, baseline.log_mass)
    chosen = None
    paid = cells = 0
    results = []
    for size in (0, *SIZES):
        masks, bracket, coupling, resets, timing = check(law, size, z)
        bound = np.minimum(bracket, coupling)
        value = conditional(law, law.evidence(masks["fresh"]))
        regret = optimal - value
        if regret.min() < -1e-8 or (regret - bound).max() > 1e-8:
            raise ArithmeticError("Precision certificate broken")
        if chosen is None and size:
            cells += law.n * size
            paid += timing["mesh"] + timing["hard"] + timing["verify"]
            if bound.max() <= TOLERANCE:
                chosen = size
        results.append((masks, bracket, coupling, resets, timing, regret))
    if chosen is None:
        chosen = 0
        paid += results[0][4]["hard"]
    return results, chosen, paid, cells


def run(stage, model="shared"):
    if stage not in ("dev", "test"):
        raise ValueError(stage)
    if stage == "test" and not (DEST / "grade.json").exists():
        raise ValueError("Lock selectors first")
    book = read(stage)
    with np.load(outfile(model, stage)) as f:
        d = dict(f)
    shape = (len(LEVELS), len(book.spans), len(book.keys))
    levels = (0, *SIZES)
    views = {
        size: {k: np.empty(shape, bool) for k in ("fresh", "reverse", "price")} for size in levels
    }
    info = {size: [] for size in levels}
    activations = []
    start = time.perf_counter()
    for i, r in enumerate(book.rows):
        for j in range(len(book.keys)):
            law = Requirements(d["p"][r, j], d["q"][r, j], book.words[r])
            data, stop, paid, cells = evaluate(law)
            for size, (v, b, c, z, t, g) in zip(levels, data, strict=True):
                for key, m in v.items():
                    views[size][key][:, r, j] = m
                info[size].append((b, c, z, t, g))
            hit = data[levels.index(stop)]
            activations.append(
                dict(
                    doc=i,
                    topic=j,
                    spans=law.n,
                    steps=stop,
                    cells=cells,
                    time_s=paid,
                    bound=np.minimum(hit[1], hit[2]).max(),
                    regret=hit[-1].max(),
                    changed=(hit[0]["fresh"] != data[0][0]["fresh"]).any(1).sum(),
                )
            )
        if i % 10 == 0 or i + 1 == len(book):
            print(model, stage, i, len(book), round(time.perf_counter() - start, 1), flush=True)
    truth = book.marks(release=stage == "test")
    sub = stats(book, truth)
    tag = sub["pos"]
    rows = []
    for size in levels:
        stats_list = info[size]
        b = np.array([v[0] for v in stats_list])
        c = np.array([v[1] for v in stats_list])[:, None]
        regret = np.array([v[4] for v in stats_list])
        bound = np.minimum(b, c)
        timing = {key + "_s": sum(v[3][key] for v in stats_list) for key in stats_list[0][3]}
        volume = sum(v[2] for v in stats_list)
        for key, z in views[size].items():
            changed = np.add.reduceat(z != views[0][key], book.ptr[:-1], axis=1) > 0
            x = details(book, truth, d, sub, z, "word", False)
            for i, cap in enumerate((*LEVELS, "all")):
                k = slice(None) if cap == "all" else i
                selected = z[k]
                now = dict(
                    model=model,
                    stage=stage,
                    steps=size,
                    policy=key,
                    level=cap,
                    spans=d["p"].size,
                    nominal=d["p"].size * size,
                    resets=volume,
                    decisions=changed[k].size,
                    different=changed[k].sum(),
                    changed_mentions=changed[:, tag][k].sum(),
                    precision=np.sum(selected & truth.marked) / max(1, int(selected.sum())),
                    partial=x["partial"][:, tag][k].mean(),
                    complete=x["complete"][:, tag][k].mean(),
                    joint=x["joint"][:, tag][k].mean(),
                    words=x["words"][:, tag][k].mean(),
                    **timing,
                )
                extra = dict(
                    avg_regret=regret[:, k].mean(),
                    max_regret=regret[:, k].max(),
                    avg_bound=bound[:, k].mean(),
                    max_bound=bound[:, k].max(),
                    certified=(bound[:, k] <= TOLERANCE).sum(),
                    simple=(np.broadcast_to(c, b.shape)[:, k] <= TOLERANCE).sum(),
                    bracket=(b[:, k] <= TOLERANCE).sum(),
                    all_three=(bound.max(1) <= TOLERANCE).sum(),
                )
                now.update(extra if key == "fresh" else dict.fromkeys(extra, np.nan))
                rows.append(now)
    write(f"clause_mesh_{model}_{stage}", rows)
    write(f"clause_mesh_{model}_{stage}_adaptive", activations)


if __name__ == "__main__":
    run(*sys.argv[1:])
