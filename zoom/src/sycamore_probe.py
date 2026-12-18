"""Observe measured copy decisions in original word coordinates, without the answer key."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import softmax

from .guten import check
from .hazel import END, MAX, Tree
from .hazel_first import survive
from .hazel_flow import edges, laws

KINDS = ("first", "prefix", "copy")
TAGS = ("first", "direct", "legal", "warm", "mean", "warm_direct")


@dataclass(frozen=True)
class Trace:
    origin: int
    parent: int
    cuts: np.ndarray
    measured: np.ndarray
    raw: np.ndarray
    mass: np.ndarray
    residual: float
    strength: float

    @classmethod
    def make(cls, z, j, raw, height):
        pos, _, _, pg = map(int, z[j, :4])
        rows = raw["cuts"][:, 0] == j
        cuts = raw["cuts"][rows, 1] + pos
        forced = raw["cuts"][rows, 3] == END
        values = raw["ends"][rows]
        check(len(cuts) > 0 and (np.diff(cuts) > 0).all() and (cuts > pos).all())
        check(not forced[:-1].any() and np.isfinite(values).all())
        mass, res, _ = survive(values, forced)
        return cls(pos, pg, cuts, ~forced, values.astype("d"), mass, float(res), float(height))


@dataclass(frozen=True)
class Probe:
    sites: np.ndarray
    pmf: np.ndarray
    value: np.ndarray
    trace: tuple
    count: int

    @classmethod
    def read(cls, question, raw, mode):
        check(mode in KINDS)
        _, pieces, items = question
        z = np.asarray(items, "i")
        depth = 1 if mode == "first" else MAX
        tree = Tree.make(z[:, 6:], depth)
        length = len(tree.tokens) - 1
        check(np.array_equal(raw["edges"][:length], edges(tree)))
        x, streams, _ = laws(tree, raw["logp"][:length])
        check(x.shape == (len(z), depth, 2))
        end = tree.reached[:, -1]
        size = tree.resolution()[:, -1]
        level = np.array([len(t) for t in tree.tokens])[end]
        direct = x[:, -1, 0]
        legal = x[:, -1, 1]
        mean = streams[end, 0] / level - np.log(size)
        prob = np.column_stack((x[:, 0, 1], direct, legal, legal * 0.25, mean, direct * 0.25))
        mass = softmax(prob, axis=0)
        check(np.allclose(mass[:, 2], np.exp(legal), atol=1.0e-10, rtol=0.0))
        if mode == "copy":
            picked = raw["nominated"][0]
            check(np.array_equal(np.argsort(-legal, kind="stable")[:4], picked))
            trace = tuple(Trace.make(z, i, raw, mass[i, 3]) for i in picked)
            for i, t in zip(picked, trace, strict=True):
                check(t.cuts[-1] <= pieces[z[i, 1]][2])
        else:
            trace = ()
        order = np.argsort(z[:, 0])
        check(np.all(np.diff(z[order, 0]) > 0) and np.isfinite(prob).all())
        values = np.column_stack((direct, legal, mean, level, size, tree.resolution()[:, 1]))
        return cls(z[order, 0], mass[order], values[order], trace, length)

    def summaries(self, spans, parent, ptr):
        a, b = spans.T
        lo = ptr[parent]
        hi = ptr[parent + 1]
        check(((lo <= a) & (a < b) & (b <= hi)).all())
        sites = self.sites
        prefix = np.vstack([np.zeros((1, len(TAGS))), np.cumsum(self.pmf, axis=0)])

        def read(u, v):
            first = sites.searchsorted(np.maximum(u, lo))
            last = sites.searchsorted(np.minimum(v, hi))
            check((last >= first).all())
            return np.maximum(prefix[last] - prefix[first], 0.0), last - first

        core, size = read(a, b)
        single, present = read(a, a + 1)
        near, _ = read(a - 3, a + 4)
        after, _ = read(a, a + 12)
        before, _ = read(a - 12, a)
        right, _ = read(b - 6, b + 1)
        local = np.minimum(sites.searchsorted(a), len(sites) - 1)
        here = present.astype(bool)
        check(np.array_equal(here, sites[local] == a))
        out = dict(visible=size, share=size / (b - a), found=present)
        for j, k in enumerate(("raw", "legal", "mean", "steps", "ties", "initial")):
            out["at_" + k] = np.where(here, self.value[local, j], 0.0)
        best = self.pmf.argmax(0)
        for j, tag in enumerate(TAGS):
            p = sites[best[j]]
            out[tag + "_inside"] = core[:, j]
            out[tag + "_at"] = single[:, j]
            out[tag + "_near"] = near[:, j]
            out[tag + "_ahead"] = after[:, j]
            out[tag + "_behind"] = before[:, j]
            out[tag + "_end"] = right[:, j]
            out[tag + "_lead"] = (a <= p) & (p < b)
            out[tag + "_distance"] = np.where((lo <= p) & (p < hi), np.clip(a - p, -224, 224), 256)
            out[tag + "_mass"] = np.broadcast_to(self.pmf[best[j], j], len(a))
        if self.trace:
            out.update(stopping(self.trace, a, b, parent))
        names = tuple("copy_" + k for k in out)
        table = np.column_stack(list(out.values())).astype("f")
        check(np.isfinite(table).all())
        return names, table


def stopping(trace, a, b, parent):
    """Distinguish an observed stop from a forced or unobserved one."""
    rows = []
    for t in trace:
        same = t.parent == parent
        exact = same & (a == t.origin)
        begins = same & (a <= t.origin) & (t.origin < b)
        cutoff = t.cuts.searchsorted(b)
        point = np.minimum(cutoff, len(t.cuts) - 1)
        available = (t.cuts[point] == b) & t.measured[point] & same
        seq = np.r_[0.0, np.cumsum(t.mass)]
        before = seq[cutoff]
        total = seq[t.cuts.searchsorted(b, "right")]
        near = seq[t.cuts.searchsorted(b + 3, "right")] - seq[t.cuts.searchsorted(b - 3)]
        stop = np.where(available, t.mass[point], 0.0)
        prefix = np.r_[0.0, np.cumsum(t.raw[:, 1] * t.measured)]
        discount = np.exp(-np.abs(a - t.origin) / 8.0) * same
        eligible = same & (t.origin < b)
        joint = np.where(begins, total, 0.0)
        rows.append(
            dict(
                starts=exact,
                inside=begins,
                never=begins * t.residual,
                reach=begins * t.strength,
                visible=exact & available,
                usable=available,
                measured=begins & available,
                last=np.where(eligible, t.cuts[-1] - b, 0),
                stopped=stop,
                paired=stop * exact,
                paired_weighted=stop * exact * t.strength,
                margin=np.where(available, t.raw[point, 0] - t.raw[point, 1], -1000.0),
                aligned=np.where(available & exact, t.raw[point, 0] - t.raw[point, 1], -1000.0),
                next_logp=np.where(available, t.raw[point, 1], -1000.0),
                end_logp=np.where(available, t.raw[point, 0], -1000.0),
                pathway=np.where(
                    available & exact, prefix[cutoff] / np.maximum(cutoff, 1), -1000.0
                ),
                closeness=discount,
                proper=joint,
                prior=before * begins,
                area=near * eligible,
                neighborhood=near * discount * eligible,
                hit=stop * begins,
                hit_prior=stop * begins * t.strength,
                total=t.strength * joint,
                similar=t.strength * discount * joint,
            )
        )
    result = {}
    for k in rows[0]:
        table = np.stack([r[k] for r in rows])
        result["end_" + k] = table.max(0)
        if k in ("inside", "reach", "usable", "measured", "total", "similar", "never", "hit_prior"):
            result["all_" + k] = table.sum(0)
    return result


def stack(records):
    keys = records[0][0]
    check(all(r[0] == keys for r in records))
    return keys, np.vstack([r[1] for r in records])


def regions(base, data, probes):
    _, d, _, _, _, _, shelf, *_ = data
    records = [
        p.summaries(np.column_stack((d["left"][i], d["right"][i])), d["parent"][i], shelf.ptr)
        for i, p in enumerate(probes)
    ]
    keys, x = stack(records)
    return replace(
        base,
        names=base.names + keys,
        x=np.concatenate((base.x, x.reshape((*base.x.shape[:2], -1))), axis=2),
    )


def intervals(base, data, probes, rows, cols):
    _, d, _, _, _, _, shelf, *_ = data
    key = rows[base.groups]
    pages = d["parent"][key, cols[base.groups]]
    check((np.diff(key) >= 0).all())
    records = []
    for i in np.unique(key):
        take = slice(key.searchsorted(i), key.searchsorted(i, "right"))
        records.append(probes[i].summaries(base.spans[take], pages[take], shelf.ptr))
    keys, x = stack(records)
    check(len(x) == len(key))
    return replace(base, names=base.names + keys, x=np.column_stack((base.x, x)))
