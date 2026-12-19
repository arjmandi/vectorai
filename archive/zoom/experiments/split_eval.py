"""Audit whether dynamic upper layers retain useful span decisions and stopping signals."""

import argparse
import json
import time
from types import SimpleNamespace

import numpy as np

from src.data import CACHE, OUT, RESULTS, squad
from src.net import Net
from src.read import END, NULL, SCORE, START, TRUNC
from src.split import SplitReader, blocks, create_codes, prepare, restore_weights, tokens

from .bounded import policies
from .candidates import sample
from .common import score, write


def evaluate(obs, d, ids, rows):
    shape = obs.shape[:2]
    true = ids == d.labels[rows, None]
    em = np.zeros(shape)
    f1 = np.zeros(shape)
    for i, j in np.ndindex(shape):
        a, b = obs[i, j, [START, END]].astype(int)
        answer = d.docs[ids[i, j]][a:b]
        em[i, j], f1[i, j] = score(answer, d.refs[rows[i]])
    return np.stack([em, f1, true, true * f1], axis=2)


def prefix(grid):
    return {f"fixed{k}": dict(kind="fixed", k=k) for k in [1, 2, 3, 4, 8]} | {
        x: y
        for x, y in grid.items()
        if x in ["two-1.5", "two-1.7", "dual-1.5", "dual-1.7", "gap-2.5"]
    }


def measure(d, rows, ids, b, obs, method, choose=False):
    arr = evaluate(obs, d, ids, rows)
    raw = obs[:, :, SCORE] - 0.5 * obs[:, :, NULL]
    s = b + 1.5 * raw
    m, n = ids.shape
    i = np.arange(m)
    config = json.loads((OUT / "bounded.json").read_text())
    policy = prefix(config)
    policy["balanced"] = dict(kind="two", center=14.0, scale=1.5, null=0.5, limit=1.0e6)
    if choose:
        found = policies(
            SimpleNamespace(
                o=obs,
                p=b,
                i=i,
                measure=lambda w, k: dict(
                    grounded=arr[i, w, 3].mean(),
                    f1=arr[i, w, 1].mean(),
                    hit=arr[i, w, 2].mean(),
                    reads=k.mean(),
                ),
            )
        )
        entries = {}
        for kind in ["two", "gap", "dual"]:
            for budget in [1.35, 1.55, 1.8, 2.1, 2.6, 3.2]:
                eligible = [u for u in found if u["kind"] == kind and u["reads"] <= budget]
                if not eligible:
                    continue
                q = max(
                    eligible, key=lambda a: 0.6 * a["grounded"] + 0.25 * a["f1"] + 0.15 * a["hit"]
                )
                entries[f"{kind}-{budget}"] = {
                    k: v for k, v in q.items() if k not in ["grounded", "f1", "hit", "reads"]
                }
        (OUT / f"splice_{method}.json").write_text(json.dumps(entries, indent=2) + "\n")
    path = OUT / f"splice_{method}.json"
    if path.exists():
        policy.update({"fit-" + k: v for k, v in json.loads(path.read_text()).items()})
    table = []
    trace = {}
    for tag, cfg in policy.items():
        if cfg["kind"] == "fixed":
            w = s[:, : cfg["k"]].argmax(1)
            cnt = np.full(len(w), cfg["k"])
        else:
            w, cnt = policies(SimpleNamespace(o=obs, p=b, i=i), cfg)
        v = arr[i, w]
        pos = arr[:, :, 2]
        late = pos[:, 4:].max(1) > 0
        trace[tag] = np.column_stack([cnt, v, w])
        table.append(
            dict(
                method=tag,
                rows=len(w),
                reads=cnt.mean(),
                one=np.mean(cnt == 1),
                p95=np.quantile(cnt, 0.95),
                truncated=obs[i, w, TRUNC].mean(),
                em=v[:, 0].mean(),
                f1=v[:, 1].mean(),
                hit=v[:, 2].mean(),
                grounded=v[:, 3].mean(),
                late_n=late.sum(),
                late_hit=v[late, 2].mean() if late.any() else None,
            )
        )
    return table, trace


def probe(n=384):
    net = Net("reader")
    d = squad("tune")
    use = sample(d, n)
    # First look at only the true-paragraph reading ability. No retrieval evidence implied.
    docs = [d.docs[j] for j in d.labels[use]]
    asks = [d.queries[i] for i in use]
    cuts = [0, 2, 4, 6, 8, 10]
    qs, _ = tokens(net.t, asks, "query")
    qcodes, qp = create_codes(net, qs, "query", cuts, batch=64)
    ds, offset = tokens(net.t, docs, "doc")
    table = []
    for anchor in ["short", "mask", "plain"]:
        data, dp = create_codes(net, ds, "doc", cuts, anchor, batch=24)
        for k in cuts:
            z = blocks(data[k], dp, ds, offset, docs)
            reader = SplitReader(net, z, k, anchor)
            reader.questions = blocks(qcodes[k], qp, qs, None, asks)
            t0 = time.perf_counter()
            ids = np.arange(len(use))
            out = reader.run(ids, ids, 24)
            y = evaluate(out[:, None, :], d, d.labels[use, None], use)[:, 0]
            table.append(
                dict(
                    anchor=anchor,
                    cut=k,
                    n=len(use),
                    em=y[:, 0].mean(),
                    f1=y[:, 1].mean(),
                    mean_logit=out[:, 2].mean(),
                    null=out[:, 3].mean(),
                    truncated=out[:, -1].mean(),
                    seconds=time.perf_counter() - t0,
                )
            )
            print(anchor, k, round(y[:, 1].mean(), 4), flush=True)
    write("splice_probe", table)


def run(tag, cut, anchor, split, bits, trained=True, n=0, choose=False):
    d = squad(split)
    rows = sample(d, n)
    prior = np.load(CACHE / f"{split}-rank.npz")
    ids = prior["prior"][rows, :8]
    b = prior["b"][rows, :8]
    method = tag + "_" + str(bits)
    key = "splice_" + split + "_" + method
    dst = CACHE / f"{key}_{len(rows)}.npz"
    if dst.exists():
        z = np.load(dst)
        assert np.array_equal(rows, z["rows"]) and np.array_equal(ids, z["ids"])
        obs = z["obs"]
    else:
        network = Net("reader")
        if trained:
            restore_weights(network, CACHE / f"student-{tag}.safetensors", cut, anchor)
        t0 = time.perf_counter()
        docs = prepare(network, d.docs, "doc", cut, anchor, bits, batch=24, keep_ids=False)
        model = SplitReader(network, docs, cut, anchor)
        model.begin([d.queries[j] for j in rows])
        print(split, "prepared", round(time.perf_counter() - t0, 1), flush=True)
        qi = np.repeat(np.arange(len(rows)), 8)
        out = []
        for start in range(0, len(qi), 4096):
            ix = slice(start, start + 4096)
            out.append(model.run(qi[ix], ids.ravel()[ix], batch=24))
            if start % 16384 == 0:
                print(split, start + len(out[-1]), round(time.perf_counter() - t0, 1), flush=True)
        obs = np.concatenate(out).reshape(len(rows), 8, -1)
        np.savez(dst, rows=rows, ids=ids, obs=obs)
    tab, trace = measure(d, rows, ids, b, obs, method, choose)
    write(key, tab)
    np.savez_compressed(
        RESULTS / (key + ".npz"),
        rows=rows,
        cluster=d.cluster[rows],
        columns=["depth", "em", "f1", "hit", "grounded", "rank"],
        **trace,
    )
    print(
        split,
        method,
        [
            (r["method"], round(r["f1"], 4), round(r["hit"], 4), round(r["reads"], 3))
            for r in tab
            if r["method"]
            in ["fixed1", "fixed8", "two-1.7", "fit-two-1.8", "fit-dual-1.8", "fit-two-2.6"]
        ],
        flush=True,
    )


def options():
    p = argparse.ArgumentParser()
    p.add_argument("tasks", nargs="+")
    p.add_argument("--tag", default="d8")
    p.add_argument("--cut", type=int, default=8)
    p.add_argument("--anchor", default="short")
    p.add_argument("--untrained", action="store_true")
    p.add_argument("--bits", type=int, nargs="+", default=[8])
    p.add_argument("--n", type=int, default=0)
    args = p.parse_args()
    for task in args.tasks:
        if task == "probe":
            probe(args.n or 384)
        else:
            for bits in args.bits:
                run(
                    args.tag,
                    args.cut,
                    args.anchor,
                    task,
                    bits,
                    not args.untrained,
                    args.n or (3072 if task in ["check", "tune"] else 0),
                    task == "tune",
                )


if __name__ == "__main__":
    options()
