"""Training-only numerical diagnosis for actual book token branches."""

import csv
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src.folio_run import device
from src.hazel import END, ROOT, read_file, tokenizer
from src.hazel_device import (
    check_siblings,
    common,
    conditional,
    independent,
    opening,
    read_ends,
    reference,
)
from src.hazel_flow import Extension, audit, edges, laws, make, nomination, output_targets, site
from src.petal import check
from src.velocity_store import check_seals


def batch():
    with (ROOT / "results" / "hazel_pilot_inputs.csv").open() as f:
        row = next(csv.DictReader(f))
    data = read_file(row["book"], row["sha"])
    prompts = np.array([len(d[0]) for d in data])
    sizes = np.array([len(make(d)[-1].parents()) for d in data])
    where = [
        0,
        int(prompts.argmax()),
        int(sizes.argmax()),
        int(np.abs(sizes - np.median(sizes)).argmin()),
    ]
    return [(i, data[i]) for i in list(dict.fromkeys(where + list(range(len(data)))))[:4]]


def write(tag, rows):
    f = ROOT / "results" / ("hazel_pilot_" + tag + ".csv")
    with f.open("x", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    with f.open() as stream:
        body = list(csv.DictReader(stream))
    check(body == [{k: str(v) for k, v in row.items()} for row in rows])


def measure(net, t, q, data):
    ids, pieces, z, tree = make(data)
    start = clock()
    root, bank = common(net, ids)
    prefill = clock() - start
    layout, h, logp = opening(net, bank, root, tree)
    branches = clock() - start - prefill
    prob, _, norm = laws(tree, logp)
    best = nomination(tree, logp, 4)
    check(len(best) == 4)
    chosen = [Extension.make(t, pieces, z[i], i, 112) for i in best]
    init = clock()
    ends = read_ends(net, bank, chosen)
    copy = clock() - init
    run = clock() - start
    final = np.concatenate([x.bounds[:, 2] == END for x in chosen])
    check(np.array_equal(ends[final, 0], ends[final, 1]))
    core = dict(
        question=q,
        prefill=len(ids),
        words=len(z),
        branches=len(layout.ids),
        arcs=len(logp),
        endpoints=len(ends),
        forced=sum(len(a.ids) for a in chosen),
        missed=sum(a.absent for a in chosen),
        censored=int((~final).sum()),
        first_sec=prefill,
        branch_sec=branches,
        end_sec=copy,
        elapsed=run,
        mass=np.exp(norm[0]),
        initial=np.exp(prob[:, 0, 1]).max(),
        resolved=np.exp(prob[:, -1, 1]).max(),
        moved=int(prob[:, 0, 1].argmax() != prob[:, -1, 1].argmax()),
        peak=mx.get_peak_memory(),
    )
    print(q, core, flush=True)
    branches = [0, *site(tree, logp)]
    deepest = max(branches, key=lambda i: len(tree.tokens[i]))
    measurements = []
    for tag, parents, full in (("ordinary", branches, False), ("joint", [deepest], True)):
        other = reference(net, bank, ids, tree, parents, full=full)
        positions = [tree.parents().index(k) for k in parents]
        for j, c, gap, law, flip in audit(tree, logp, other, positions):
            measurements.append(
                dict(
                    question=q,
                    method=tag,
                    parent=j,
                    depth=len(tree.tokens[tree.parents()[j]]),
                    labels=c,
                    gap=gap,
                    law=law,
                    flip=flip,
                )
            )
    # End control uses an ordinary full concatenation and the same output positions.
    longest = max(chosen, key=lambda v: len(v.ids))
    k = next(k for k, v in enumerate(chosen) if v is longest)
    a = sum(len(v.bounds) for v in chosen[:k])
    obs = ends[a : a + len(longest.bounds)]
    pos, arcs = output_targets([longest])
    reference_end = independent(net, ids + longest.ids)[mx.array(pos + len(ids))]
    expected = conditional(net, reference_end, arcs).reshape(-1, 2)
    gap = np.max(np.abs(obs - expected))
    law = np.max(np.abs((obs[:, 0] - obs[:, 1]) - (expected[:, 0] - expected[:, 1])))
    flips = int((obs.argmax(1) != expected.argmax(1)).sum())
    measurements.append(
        dict(
            question=q,
            method="copy",
            parent=-1,
            depth=len(longest.ids),
            labels=len(expected),
            gap=gap,
            law=law,
            flip=flips,
        )
    )
    sibling = check_siblings(net, bank, root, tree, layout, logp)
    check(len(edges(tree)) == len(logp))
    print(
        "audit",
        q,
        len(branches),
        max(r["gap"] for r in measurements),
        sum(r["flip"] for r in measurements),
        sibling,
        flush=True,
    )
    return core, measurements, dict(question=q, **sibling)


def run():
    check_seals(
        "HAZEL-PLAN",
        "HAZEL-CORE",
        "HAZEL-PILOT-PLAN",
        "HAZEL-PILOT-INPUTS",
        "HAZEL-INPUT-CODE",
        "HAZEL-FLOW",
        "HAZEL-DEVICE",
        "HAZEL-PILOT-CODE",
    )
    rows = batch()
    t = tokenizer()
    net, elapsed = device()
    mx.set_cache_limit(160 * 1024**2)
    print("loaded", elapsed, mx.__version__, flush=True)
    book, checkpoints, tests = [], [], []
    for q, data in rows:
        a, b, c = measure(net, t, q, data)
        book.append(a)
        checkpoints.extend(b)
        tests.append(c)
    write("runtime", book)
    write("compared", checkpoints)
    write("siblings", tests)


if __name__ == "__main__":
    run()
