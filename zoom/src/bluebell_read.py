"""Bind repeated physical views to the same question. Prompt ID includes the literal text."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .bluebell import ANSWERS, LEVELS, PROBES, paths, prompts
from .bluebell_device import Tree
from .freesia import batches
from .guten import check
from .hyacinth_device import encode


@dataclass(frozen=True)
class Pack:
    ids: tuple
    lookup: np.ndarray
    labels: tuple
    sizes: np.ndarray
    sha: str
    logical: int

    @classmethod
    def make(cls, t, items):
        table = []
        labels = tuple(encode(t, k) for k in ANSWERS)
        check(len({x[0] for x in labels}) == 3 and all(2 not in x for x in labels))
        pos = np.empty((len(items), len(LEVELS)), "i")
        n = np.empty_like(pos)
        h = sha256()
        for i, item in enumerate(items):
            assigned = {}
            for j, view in enumerate(paths(item)):
                if view.bits not in assigned:
                    assigned[view.bits] = len(table)
                    group = []
                    for text, options in prompts(item.question, view.bits):
                        check(options == ANSWERS[: len(options)])
                        seq = encode(t, text)
                        h.update(np.asarray((len(seq), *seq), dtype="<i4").tobytes())
                        group.append(seq)
                    check(len(set(group)) == len(PROBES))
                    table.append(tuple(group))
                pos[i, j] = assigned[view.bits]
                n[i, j] = view.count
        check(
            np.array_equal(np.unique(pos), np.arange(len(table)))
            and (np.diff(n, axis=1) >= 0).all()
        )
        check(not (pos[:-1, -1] >= pos[1:, 0]).any())
        lengths = np.asarray([[len(x) for x in group] for group in table], dtype="i")
        h.update(pos.tobytes())
        h.update(n.tobytes())
        return cls(tuple(table), pos, labels, n, h.hexdigest(), int(lengths[pos].sum()))


def capture(net, pack):
    from .bluebell_device import batch

    n = len(pack.ids)
    scores = np.full((n, 7, 3, 2), np.nan, "f")
    heads = np.full((n, 7, 8, 5, 3), np.nan, "f")
    features = np.full((n, 7, 512), np.nan, dtype="f2")
    first = tuple(x[0] for x in pack.labels)
    padded = count = targets = states = unc = inputs = 0
    gap = step = 0.0
    longest = 0
    for width, columns in ((3, range(4)), (2, range(4, 7))):
        tree = Tree.make(pack.labels[:width])
        ix = [(i, j) for i in range(n) for j in columns]
        x = [pack.ids[i][j] for i, j in ix]
        longest = max(longest, max(map(len, x)))
        inputs += sum(map(len, x))
        unc += sum(v.count(2) for v in x)
        targets += len(ix) * sum(map(len, tree.labels))
        states += len(ix) * len(tree.states)
        for group in batches(x, 24, 3200):
            count += 1
            q = [x[i] for i in group]
            padded += max(map(len, q)) * len(q)
            out, bill = batch(net, q, tree, first)
            gap = max(gap, bill["gap"])
            step = max(step, bill["step"])
            for p, k in enumerate(group):
                i, j = ix[k]
                scores[i, j, :width] = out["logp"][p]
                heads[i, j] = out["channels"][p]
                features[i, j] = out["root"][p]
    data = dict(
        logp=scores, internal=heads, features=features, lookup=pack.lookup, words=pack.sizes
    )
    stats = dict(
        questions=len(pack.lookup),
        logical=pack.lookup.size * 7,
        distinct=n,
        physical=n * 7,
        inputs=inputs,
        logical_inputs=pack.logical,
        unknown=unc,
        longest=longest,
        padded=padded,
        targets=targets,
        states=states,
        batches=count,
        gap=gap,
        step=step,
        signature=pack.sha,
    )
    verify(pack, data)
    return data, stats


def verify(pack, data):
    n = len(pack.ids)
    check(np.array_equal(data["lookup"], pack.lookup) and np.array_equal(data["words"], pack.sizes))
    scores = data["logp"]
    check(
        scores.shape == (n, 7, 3, 2)
        and data["internal"].shape == (n, 7, 8, 5, 3)
        and data["features"].shape == (n, 7, 512)
    )
    check(np.isfinite(data["internal"]).all() and np.isfinite(data["features"]).all())
    check(
        np.isfinite(scores[:, :4]).all()
        and np.isfinite(scores[:, :, :2]).all()
        and np.isnan(scores[:, 4:, 2]).all()
    )
    check(np.nanmax(scores) <= 1e-6 and np.nanmax(scores[:, :, :, 0] - scores[:, :, :, 1]) < 1e-5)
