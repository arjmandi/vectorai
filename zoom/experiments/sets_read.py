"""Run all eight trained readers at the same offered quotation sites."""

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

from src.data import RESULTS
from src.quotation_flow import Layout
from src.quotation_heads import FAMILY, SEEDS, SHOW, curve, serve
from src.quotation_offer import proposals
from src.subview_offer import WIDTH

from .common import write
from .edit_build import features, get
from .ladder_views import LEVELS
from .quotation_build import AREA
from .quotation_fit import restore
from .quotation_grade import read
from .route_read import LIMIT
from .subview_fit import batch


def check(items):
    for k in items:
        for line in Path(f"SUBVIEW_SETS{k}.sha256").read_text().splitlines():
            sha, path = line.split(None, 1)
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != sha:
                raise ArithmeticError("Unexpected change to " + path)


def saved(group):
    return RESULTS / f"sets_plans_{group}.npz"


def cache(p, i):
    return AREA / f"prediction-{p}-{i}.npz"


def eligible(inputs, doc, obs, direct):
    records = []
    for j, k in enumerate(direct):
        raw = proposals(doc, obs, inputs, j).arrays()
        records.append({name: v[k : k + 1] for name, v in raw.items()})
    return batch(records, False)


@torch.inference_mode()
def encode(b, models):
    start = time.perf_counter()
    arrays = [{} for _ in range(3)]
    seconds = {}
    for fit in FAMILY:
        t = time.perf_counter()
        terms = ("rates", "shares") if fit == "direct" else ("h", "d")
        for seed in SEEDS:
            y = models[fit, seed](b)
            for k, v in enumerate(arrays):
                r = int(b["count"][k])
                for name in terms:
                    a = y[name][k].numpy().astype(float)
                    if name == "d":
                        a = a[:r, :r]
                    elif name != "shares":
                        a = a[:r]
                    v[f"{fit}.{seed}.{name}"] = a
        seconds[fit] = time.perf_counter() - t
    seconds["total"] = time.perf_counter() - start
    return arrays, seconds


def load_cache(p, i, j):
    with np.load(cache(p, i)) as source:
        return {key[2:]: source[key] for key in source.files if key.startswith(f"{j}.")}


def run(group):
    check(["", "_BUILD", "_TRAIN", "_PLAN", "_FROZEN"])
    rows, ids, counts, _, _ = read(group)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    begin = time.perf_counter()
    models = {(name, k): restore(name, k) for k in SEEDS for name in FAMILY}
    setup = time.perf_counter() - begin
    masks = np.full((len(ids), 3, len(SHOW), LIMIT), -1, dtype=np.int32)
    hashes = np.full((len(ids), 3), "", dtype="U64")
    stats = []
    per = []
    n = 0
    for p, spec in rows.items():
        for (doc, obs), (_, i, ident, earlier) in zip(features(p), spec, strict=True):
            if ident != doc.identifier or ident != ids[n] or i != doc.i or doc.target is not None:
                raise ArithmeticError("Missing or repeated article")
            start = time.perf_counter()
            row = get(p, i, True)
            plan = earlier["direct"]
            views = row.unpack(plan)
            x = eligible(row, doc, obs, plan)
            prep = time.perf_counter() - start
            data, bill = encode(x, models)
            stored = {f"{j}.{k}": v for j, parts in enumerate(data) for k, v in parts.items()}
            np.savez(cache(p, i), **stored)
            stats.append(
                dict(
                    id=ident, part=p, index=i, setup=setup if n == 0 else 0.0, features=prep, **bill
                )
            )
            for j, (k, view) in enumerate(zip(counts[n], views, strict=True)):
                if k < 2:
                    continue
                q = Layout.build(view, doc.z[list(view)], WIDTH)
                r = len(q.sizes)
                if int(x["count"][j]) != r or not np.array_equal(x["size"][j, :r].numpy(), q.term):
                    raise ArithmeticError("Mismatch of training and deployment counts")
                cap = WIDTH * np.arange(1, k + 1)
                t = time.perf_counter()
                values = curve(data[j], q.term)
                u = time.perf_counter()
                masks[n, j, :, :k] = serve(q.sizes, cap, values)
                end = time.perf_counter()
                hashes[n, j] = hashlib.sha256(np.ascontiguousarray(values).data).hexdigest()
                per.append(
                    dict(
                        id=ident,
                        part=p,
                        index=i,
                        level=LEVELS[j],
                        runs=r,
                        entries=values.shape[-1],
                        expand=u - t,
                        solve=end - u,
                    )
                )
            n += 1
            if i % 120 == 0:
                print(group, p, i, n, len(per), round(time.perf_counter() - begin, 3), flush=True)
    if n != len(ids) or len(per) != (counts >= 2).sum():
        raise ArithmeticError("Missing cases")
    write("sets_timing_" + group, stats)
    write("sets_search_" + group, per)
    record = dict(ids=ids, counts=counts, plan=masks, method=SHOW, sha256=hashes)
    if saved(group).exists():
        with np.load(saved(group)) as f:
            if any(not np.array_equal(f[k], v) for k, v in record.items()):
                raise ArithmeticError("Decisions changed")
    else:
        np.savez_compressed(saved(group), **record)
    print("sealed", n, len(per), round(time.perf_counter() - begin, 2), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
