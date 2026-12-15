"""Re-run the reference reader on real pools at full precision including new first-hop choices."""

import argparse

import mlx.core as mx
import numpy as np

from src.beam import ROOT, Beam

from .beam_inputs import Pool
from .beam_score import predict
from .common import write


def compare(split, sample, full, batch, net):
    source = ROOT / ("beam_" + split + ("" if full else f"_pilot{sample}") + ".npz")
    pool = Pool(split)
    with np.load(source) as f:
        first, second = f["first"], f["second"]
        eligible = f["which"][pool.n[f["which"]] > 2]
        assert int(f["log"][::2, 1].sum()) == len(f["which"])
    if full:
        # Purposive near-tie audit. It is not a representative estimate.
        x = -np.sort(-first[eligible])[:, :3]
        y = -np.sort(-second[eligible].reshape(len(eligible), -1))[:, :2]
        gap = np.minimum.reduce([x[:, 0] - x[:, 1], x[:, 1] - x[:, 2], y[:, 0] - y[:, 1]])
        rows = eligible[np.argsort(gap, kind="stable")[:sample]]
    else:
        rows = eligible
    a = np.full_like(first, -np.inf)
    b = np.full_like(second, -np.inf)
    for stage, tensor, ref in [(1, a, first), (2, b, second)]:
        keys, values, detail = predict(net, pool, rows, stage, a, batch)
        for (i, j, k), val in zip(keys, values, strict=True):
            if k == -1:
                tensor[i, j] = val
            else:
                tensor[i, j, k] = val
        match = np.isfinite(tensor) & np.isfinite(ref)
        print(
            split,
            stage,
            detail,
            "common",
            match.sum(),
            "worst",
            np.max(abs(tensor[match] - ref[match])),
            flush=True,
        )
    records = []
    for i in rows:
        rec = dict(row=int(i))
        for tag, u, v in [("anchor", first[i], a[i]), ("pair", second[i], b[i])]:
            keep = np.isfinite(u) & np.isfinite(v)
            rec[tag + "_common"] = int(keep.sum())
            rec[tag + "_max"] = abs(u[keep] - v[keep]).max()
            rec[tag + "_mean"] = abs(u[keep] - v[keep]).mean()
            rec[tag + "_changed"] = int(u.argmax() != v.argmax())
        rec["top_two_changed"] = int(
            not np.array_equal(
                np.argsort(-first[i], kind="stable")[:2], np.argsort(-a[i], kind="stable")[:2]
            )
        )
        rec["set_changed"] = int(
            set(divmod(int(second[i].argmax()), 10)) != set(divmod(int(b[i].argmax()), 10))
        )
        records.append(rec)
    print(split, {k: sum(r[k] for r in records) for k in records[0] if "changed" in k}, flush=True)
    write(f"beam_precision_{split}_" + ("ties" if full else "pilot"), records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=["tune", "test"])
    p.add_argument("--full", action="store_true")
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--batch", type=int, default=12)
    args = p.parse_args()
    network = Beam(mx.float32)
    for split in args.splits:
        compare(split, args.n, args.full, args.batch, network)
