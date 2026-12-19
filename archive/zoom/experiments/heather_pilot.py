"""Fresh suffixes and independent numerical references on unmarked fitting prompts."""

import csv
import sys
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src.folio_run import device
from src.guten import check
from src.hazel_device import attach, independent
from src.heather_bank import ROOT
from src.heather_device import (
    SAMPLED,
    SUBSET,
    context,
    fields,
    reduce,
    suffix,
    tensor,
)
from src.heather_probe import cast, compare, discrepancy, inputs, read, reference, sha
from src.tulip import save
from src.velocity_store import check_seals

SEALS = (
    "HEATHER-PLAN",
    "HEATHER-INPUTS",
    "HEATHER-PILOT-PLAN",
    "HEATHER-PILOT-PACK",
    "HEATHER-BANK-CORE",
    "HEATHER-BANK-CODE",
    "HEATHER-FLOW-CORE",
    "HEATHER-DEVICE-CORE",
    "HEATHER-PILOT-CORE",
    "HEATHER-PILOT-CODE",
)


def commit(name, rows, act):
    f = ROOT / "results" / ("heather_pilot_" + name + ".csv")
    if act == "export":
        with f.open("w", newline="") as g:
            w = csv.DictWriter(g, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    with f.open() as g:
        for i, (before, after) in enumerate(zip(csv.DictReader(g), rows, strict=True)):
            check(set(before) == set(after))
            for k, v in after.items():
                if k.endswith("_ms") or k == "peak":
                    check(float(before[k]) >= 0 and v >= 0)
                else:
                    check(before[k] == str(v), f"Diverging {name} row {i} {k} {before[k]} and {v}")
    print("verified", name, len(rows), flush=True)


def timed(fn, *args):
    mx.synchronize()
    start = clock()
    result = fn(*args)
    mx.synchronize()
    return result, (clock() - start) * 1000


def hidden(net, h):
    z = net.model.embed_tokens.as_linear(h[-1:])[0].astype(mx.float32)
    return tensor(z)


def controls(net, x, bank, tasks, ending, a, b):
    measured = []
    for label, q, obs in zip(("actual", "fixed"), tasks, (a, b), strict=True):
        seq = q.tolist() + ending.tolist()
        base = attach(net, bank, seq)
        same = tensor(obs.last)
        attached = tensor(base)
        check(np.array_equal(same, attached))
        full = independent(net, x.ids.tolist() + seq)[-len(seq) :]
        other = tensor(full)
        z = hidden(net, obs.last)
        y = hidden(net, full)
        score = discrepancy(same, other)
        altered = np.array(ending, copy=True)
        altered[-1] = 17 if altered[-1] != 17 else 19
        tmp = suffix(net, x, bank, q, altered)
        z2 = tensor(tmp.last)
        leak = float(np.max(np.abs(z2[:-1] - same[:-1])))
        effect = float(np.max(np.abs(z2[-1] - same[-1])))
        check(
            leak == 0.0
            and effect > 0.0
            and np.array_equal(tensor(tmp.law[:, 0]), tensor(obs.law[:, 0]))
        )
        gap = 0.0
        for i in SAMPLED:
            query, key, scale = obs.sample[i]
            exact = reference(
                tensor(query), tensor(key), scale, len(x.ids), len(q), x.left, x.right
            )
            record = tensor(obs.law[i])[:, list(SUBSET)]
            gap = max(gap, float(np.max(abs(exact - record))))
        check(gap < 3e-5)
        measured.append(
            dict(
                suffix=label,
                request=len(q),
                attention_gap=gap,
                causal=leak,
                effect=effect,
                same_attachment=1,
                **score,
                logit_gap=float(np.max(np.abs(z - y))),
                flip=int(z.argmax() != y.argmax()),
                full_sha=sha(other),
                hidden_sha=sha(same),
            )
        )
    # Reuse the same prefix in the opposite order, observing the identical projections.
    for q, obs in zip(tasks, (a, b), strict=True):
        fresh = suffix(net, x, bank, q, ending, True)
        check(
            np.array_equal(tensor(fresh.law), tensor(obs.law))
            and np.array_equal(tensor(fresh.last), tensor(obs.last))
        )
    return measured


def once(net, task, j, act):
    x = task.prefix(j)
    first, rank = task.association(j)[0]
    info = dict(key=int(task.keys[j]), question=first, rank=rank + 1)
    pair = (task.task(first + 1), task.task(0))
    begin = clock()
    bank, prefill = timed(context, net, x.ids)
    neutral, fixed = timed(suffix, net, x, bank, pair[1], task.ending, True)
    actual, response = timed(suffix, net, x, bank, pair[0], task.ending, True)
    out, flow = timed(fields, actual.law, neutral.law)
    y, collect = timed(reduce, x, out)
    f = ROOT / "tmp" / "heather" / f"pilot_field_{int(task.keys[j])}.npz"
    check(f.exists() or act == "export")
    t = clock()
    raw = y.astype("f")
    proof = save(f, dict(field=raw))
    end = clock()
    timing = dict(
        **info,
        prefix=len(x.ids),
        request=len(pair[0]),
        words=x.count,
        prefill_ms=prefill,
        fixed_ms=fixed,
        response_ms=response,
        flow_ms=flow,
        collect_ms=collect,
        write_ms=1000 * (end - t),
        total_ms=1000 * (end - begin),
        sha=proof,
        bytes=f.stat().st_size,
        peak=mx.get_peak_memory(),
    )
    c = controls(net, x, bank, pair, task.ending, actual, neutral)
    laws, z = compare(
        x, tensor(actual.law), tensor(neutral.law), tensor(out), dict.fromkeys(SAMPLED, SUBSET)
    )
    formats = []
    for fmt, v in cast(y).items():
        gap = discrepancy(y, v)
        cols = v[:-1, :, :, 0].mean(axis=1)
        full = y[:-1, :, :, 0].mean(axis=1)
        formats.append(
            dict(
                **info, format=fmt, **gap, top_changes=int((cols.argmax(0) != full.argmax(0)).sum())
            )
        )
    records = dict(
        timing=[timing],
        checks=[dict(**info, **v) for v in c],
        comparison=[dict(**info, **z)],
        laws=[dict(**info, **v) for v in laws],
        storage=formats,
    )
    print(info, len(x.ids), round(timing["total_ms"], 2), round((clock() - begin), 3), flush=True)
    return records


def run(act):
    check(act in ("export", "verify"))
    check_seals(*SEALS)
    if act == "verify":
        check_seals("HEATHER-PILOT-RESULT")
    (r,) = read("pilot")
    task = inputs("pilot", r)
    net, loading = device()
    mx.set_cache_limit(160 * 1024**2)
    print("fresh", mx.__version__, loading, task.pilot(), flush=True)
    t = clock()
    out = [once(net, task, j, act) for j in task.pilot()]
    for k in out[0]:
        commit(k, [v for d in out for v in d[k]], act)
    print(act, "wall", round(clock() - t, 3), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
