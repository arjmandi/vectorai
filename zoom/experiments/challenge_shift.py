"""Frozen opening decisions on MRQA windows. Labels enter only as evaluation outcomes."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.data import OUT, RESULTS
from src.pointer import votes

from .aperture_eval import HOME
from .challenge import LABELS, Panel
from .challenge_frontier import evaluation
from .common import bootstrap, score, write
from .mrqa import data, read
from .pointer_eval import references


class Shift(Panel):
    def __init__(self, split, tag):
        self.split, self.tag = split, tag
        d = data(split)
        ids, b, obs = read(d, split)
        with np.load(HOME / f"transfer-{split}-{tag}.npz") as f:
            assert np.array_equal(f["ids"], ids)
            x = f["pointers"]
            slots = f["slots"]
        self.pointers = x
        self.evidence = self.raw = x[:, :, 2]
        self.confidence = x[:, :, 3]
        n = len(ids)
        self.answers = np.zeros((n, 8, 4))
        hit = np.zeros_like(b)
        em = np.zeros_like(b)
        f1 = np.zeros_like(b)
        for i, j in np.ndindex(ids.shape):
            addr = ids[i, j]
            h = float(addr in d.targets[i])
            hit[i, j] = h
            start, end = obs[i, j, :2].astype(int)
            em[i, j], f1[i, j] = score(d.docs[addr][start:end], d.refs[i])
            a, c = slots[i, j]
            assert 0 <= a < c <= len(d.docs[addr])
            m, v = score(d.docs[addr][a:c], d.refs[i])
            self.answers[i, j] = [m, v, h, h * v]
        seq = np.arange(n)
        self.t = SimpleNamespace(
            o=obs,
            p=b,
            hit=hit,
            f1=f1,
            em=em,
            support=f1 * hit,
            ids=ids,
            rows=seq,
            i=seq,
            cluster=d.group,
        )
        self.orders = {}
        self.base = references(self.t)
        self.cache = {}
        chosen, vals = votes(b, x, **json.loads((OUT / f"pointer_{tag}.json").read_text()))
        self.conf = vals[:, 0]
        self.direct = np.column_stack([self.answers[seq, chosen], np.zeros((n, 2)), np.ones(n)])


def run(split, tag="main"):
    a = Shift(split, tag)
    t = a.t
    base = a.baseline()
    original = pd.read_csv(RESULTS / f"shift_{split}.csv").set_index("method")
    for k in ["fixed1", "fixed2", "fixed4", "fixed8", "two-1.7"]:
        z = base[k].mean(0)
        for field in ("em", "f1", "hit", "reads"):
            assert np.isclose(z[LABELS.index(field)], original.loc[k, field]), (field, k)
    opts = json.loads((OUT / f"competition_{tag}.json").read_text())
    for k, config in opts.items():
        base[k] = a.verify(config, True)[0]
    rows = []
    pairs = []
    late = (t.hit[:, 4:] > 0).any(1) & ~(t.hit[:, :4] > 0).any(1)
    # Restrict the late marker in the static comparator to questions with no earlier
    # marked overlapping window. Source hit and answer outcomes already use all references.
    rank = np.where(t.hit.any(1), t.hit.argmax(1), 8)
    np.testing.assert_array_equal(late, (rank >= 4) & (rank < 8))
    for k, g in base.items():
        rows.append(
            dict(
                method=k,
                n=len(g),
                **dict(zip(LABELS, g.mean(0), strict=True)),
                late_n=late.sum(),
                late_hit=g[late, 2].mean(),
                late_f1=g[late, 1].mean(),
                p95_depth=np.quantile(g[:, 4], 0.95),
            )
        )
        if k not in (
            "prior_0.0",
            "mixed_0.01",
            "joint_0.0",
            "joint_0.005",
            "joint_0.01",
            "direct_0.0",
        ):
            continue
        print(split, k, *[round(x, 4) for x in g.mean(0)], round(g[late, 2].mean(), 4), flush=True)
        for ref in ("fixed8", "two-1.7", "direct_0.0"):
            if ref == k:
                continue
            for j in (1, 2, 4, 5):
                d, lo, hi = bootstrap(g[:, j] - base[ref][:, j], t.cluster, n=2500)
                pairs.append(dict(method=k, baseline=ref, metric=LABELS[j], delta=d, lo=lo, hi=hi))
    write(f"competition_{tag}_{split}", rows)
    write(f"competition_{tag}_{split}_diff", pairs)
    np.savez_compressed(RESULTS / f"competition_{tag}_{split}.npz", rows=t.rows, **base)
    a.late = late
    evaluation(a, 2500)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        run(split)
