"""Measure quote branches without asking for a single source label."""

import csv
import json
import sys
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src.folio_run import device
from src.hazel import HOME, ROOT, read_file, tokenizer
from src.hazel_device import (
    check_siblings,
    common,
    conditional,
    independent,
    opening,
    read_ends,
    reference,
)
from src.hazel_flow import audit, laws, make, output_targets
from src.hazel_measure import (
    Reply,
    choose,
    contents,
    identical,
    inputs,
    openings,
    path,
    receipt,
    recheck,
)
from src.petal import check
from src.velocity_store import check_seals


def measure(t, net, row, verify=False, full=False):
    begin = clock()
    ids, pieces, z, tree = make(row)
    start = clock()
    root, bank = common(net, ids)
    split = clock()
    layout, _, logp = opening(net, bank, root, tree)
    chosen, w, norm = openings(t, pieces, z, tree, logp)
    ready = clock()
    ends = read_ends(net, bank, chosen)
    stop = clock()
    result = Reply.make(ids, tree, logp, w, norm, chosen, ends)
    timer = dict(
        prefill_sec=split - start,
        branch_sec=ready - split,
        end_sec=stop - ready,
        elapsed=clock() - begin,
    )
    if not verify:
        return result, timer
    _, streams, _ = laws(tree, logp)
    choices = [i for i in tree.parents()[1:] if len(tree.edges[i]) > 1]
    chosen_states = [0]
    if choices:
        chosen_states.append(max(choices, key=lambda i: streams[i, 1]))
    other = reference(net, bank, ids, tree, chosen_states)
    positions = [tree.parents().index(k) for k in chosen_states]
    results = audit(tree, logp, other, positions)
    test = check_siblings(net, bank, root, tree, layout, logp)
    check(test["altered"] == 0 and test["leak"] == 0)
    # Copy the longest requested suffix again, starting from a fresh prompt.
    n = diff = flip = 0
    if full:
        ix = int(np.argmax([len(v.ids) for v in chosen]))
        item = chosen[ix]
        offset = sum(len(v.bounds) for v in chosen[:ix])
        pos, arc = output_targets([item])
        h = independent(net, ids + item.ids)[mx.array(pos + len(ids))]
        y = conditional(net, h, arc).reshape(-1, 2)
        n = len(y)
        observed = ends[offset : offset + n]
        diff = float(np.abs(observed - y).max())
        flip = int((observed.argmax(1) != y.argmax(1)).sum())
    return result, dict(
        branches=len(results),
        labels=sum(v[1] for v in results),
        log_gap=max(v[2] for v in results),
        conditional_gap=max(v[3] for v in results),
        root_flip=results[0][-1],
        split_flip=sum(v[-1] for v in results[1:]),
        end_tests=n,
        end_gap=diff,
        end_flips=flip,
        **test,
    )


def record(tag, part, values):
    f = ROOT / "results" / f"hazel_{part}_{tag}.csv"
    if not f.exists():
        partfile = f.with_suffix(".pending")
        with partfile.open("w", newline="") as s:
            w = csv.DictWriter(s, fieldnames=values[0])
            w.writeheader()
            w.writerows(values)
        partfile.replace(f)
    with f.open() as s:
        rows = list(csv.DictReader(s))
    check(rows == [{k: str(v) for k, v in row.items()} for row in values])


def run(part, job):
    check(job in ("export", "verify"))
    base = [
        "HAZEL-" + k
        for k in (
            "PLAN",
            "CORE",
            "FLOW",
            "INPUT-CODE",
            "PILOT",
            "DEVICE",
            "READ-PLAN",
            "MEASURE",
            "READ-CODE",
            part.upper() + "-INPUTS",
        )
    ]
    if job == "verify":
        base.append("HAZEL-" + part.upper() + "-READ")
    check_seals(*base)
    t = tokenizer()
    net, elapsed = device()
    mx.set_cache_limit(160 * 1024**2)
    print("loaded", elapsed, mx.__version__, flush=True)
    records, checks, times = [], [], []
    for b, row in enumerate(inputs(part)):
        book = row["book"]
        key = row["sha"]
        meter = HOME / f"{book}-clock.json"
        if job == "export" and not path(book).exists():
            prompt = read_file(book, key)
            replies = []
            ticks = []
            for q, data in enumerate(prompt):
                r, timer = measure(t, net, data)
                replies.append(r)
                ticks.append(timer)
                if q % 5 == 0:
                    print(
                        part,
                        b,
                        book,
                        q,
                        r.summary["words"],
                        round(timer["elapsed"], 2),
                        round(sum(v["elapsed"] for v in ticks), 2),
                        mx.get_peak_memory(),
                        flush=True,
                    )
            estimate = {k: sum(v[k] for v in ticks) for k in ticks[0]}
            estimate.update(book=book, input=key, peak=mx.get_peak_memory(), mlx=mx.__version__)
            temp = meter.with_suffix(".pending")
            temp.write_text(json.dumps(estimate))
            temp.replace(meter)
            receipt(row, replies)
        original, raw = contents(row)
        before = [recheck(t, *v) for v in zip(original, raw, strict=True)]
        records.append(receipt(row, before))
        stamp = json.loads(meter.read_text())
        check(stamp["book"] == book and stamp["input"] == key and stamp["elapsed"] > 0)
        times.append(stamp)
        if job == "verify":
            ix = choose(key)
            fresh, sample = measure(t, net, original[ix], True, b % 10 == 0)
            identical(raw[ix], fresh.values)
            checks.append(dict(book=book, q=ix, **sample))
        print("checked", job, part, b, book, records[-1]["raw"], flush=True)
    record("read", part, records)
    record("clock", part, times)
    if job == "verify":
        record("control", part, checks)


if __name__ == "__main__":
    run(*sys.argv[1:])
