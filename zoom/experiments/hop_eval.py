"""Whole support sets, address recall and comparable display cost for the two narrative tasks."""

import sys

import numpy as np
import pandas as pd

from .common import bootstrap, write
from .hop_data import HOME, chapter, labels, titles
from .hop_features import signals
from .hop_fit import MODES, gather, predicted
from .volume_data import full, gold

CUTS = (1, 3, 5, 8, 16, 32)
DIRECT = (
    "bm",
    "tfidf",
    "stem",
    "chapter",
    "plain",
    "characters",
    "bigrams",
    "dense",
    "raw",
    "late",
    "sparse_dense",
    "bm_dense",
    "mixed",
)


def order(x, idx=None):
    k = np.argsort(-x, axis=1, kind="stable")[:, :32]
    return k if idx is None else gather(idx, k)


def common(j, task, modes=MODES):
    if task == "hop":
        x = signals(j)
        d = {k: order(x[k]) for k in DIRECT}
        for mode in modes:
            idx, s = predicted(mode, j)
            d[mode] = order(s, idx)
    elif task == "volume":
        from .volume_features import ranks

        d = ranks(j, modes)
    else:
        raise ValueError(task)
    return d


def records(j, task):
    if task == "volume":
        return full(j), gold(j)
    x, y = chapter(j), labels(j)
    y["strict"] = y["aligned"] = [[i] for i in range(len(x["docs"]))]
    return x, y


class Evidence:
    def __init__(self, x, y):
        self.lengths = np.array([len(p.split()) for p in x["docs"]])
        self.hops = np.asarray(y["hops"])
        self.n = len(self.hops)
        self.pairs = [(i, k) for i, row in enumerate(y["target"]) for k in row]
        self.rows = np.array([i for i, k in self.pairs])
        self.needed = np.bincount(self.rows, minlength=self.n)
        self.strict = np.array([all(y["strict"][k] for k in row) for row in y["target"]])
        self.aligned = np.array([all(y["aligned"][k] for k in row) for row in y["target"]])
        self.addresses = [(n, t) for n, (i, k) in enumerate(self.pairs) for t in y["aligned"][k]]
        self.evid = np.array([n for n, t in self.addresses], int)
        self.addr = np.array([t for n, t in self.addresses], int)
        first = [[y["aligned"][k][0] for k in row if y["aligned"][k]] for row in y["target"]]
        self.span = np.array([max(a) - min(a) if a else 0 for a in first])
        starts = np.r_[0, self.lengths.cumsum()[:-1]]
        self.distance = np.array([starts[max(a)] - starts[min(a)] if a else 0 for a in first])

    def evaluate(self, idx):
        assert (
            len(idx) == self.n
            and idx.shape[1] >= 32
            and (np.diff(np.sort(idx, axis=1), axis=1) > 0).all()
        )
        assert idx.min() >= 0 and idx.max() < len(self.lengths)
        first = np.full(len(self.pairs), 1000000000)
        if len(self.evid):
            loc = idx[self.rows[self.evid]] == self.addr[:, None]
            np.minimum.at(first, self.evid, np.where(loc.any(1), loc.argmax(1) + 1, 1000000000))
        when = np.zeros(self.n, int)
        np.maximum.at(when, self.rows, first)
        words = self.lengths[idx].cumsum(1)
        out = {}
        for k in CUTS:
            n = np.bincount(self.rows, weights=(first <= k), minlength=self.n)
            out[k] = dict(
                complete=(when <= k).astype(float),
                fraction=n / self.needed,
                any=(n > 0).astype(float),
                words=words[:, k - 1],
            )
        return out

    def subsets(self, task):
        result = dict(
            primary=self.aligned,
            **{f"hop{k}": self.aligned & (self.hops == k) for k in range(1, 5)},
        )
        if task == "volume":
            result.update(
                strict=self.strict,
                all=np.ones(self.n, bool),
                distant=self.aligned & (self.distance >= 10000),
            )
        return result


def compare(task, split, suffix, extra=None, modes=MODES, verify=None):
    rows = []
    for j in titles(split):
        x, y = records(j, task)
        meta = Evidence(x, y)
        d = common(j, task, modes)
        if extra is not None:
            d.update(extra(j))
        for name, idx in d.items():
            score = meta.evaluate(idx)
            for subset, mask in meta.subsets(task).items():
                if not mask.any():
                    continue
                for k, v in score.items():
                    val = {t: w[mask].mean() for t, w in v.items()}
                    if task == "volume" and j == 37 and subset == "all":
                        val.update(complete=0.0, fraction=0.0, any=0.0)
                    rows.append(
                        dict(book=j, subset=subset, method=name, k=k, n=int(mask.sum()), **val)
                    )
    tag = f"{task}_{suffix}_{split}"
    df = pd.DataFrame(rows)
    df.to_csv(HOME / (tag + "_raw.csv"), index=False)
    output = []
    view = df[df.book != 37] if task == "volume" else df
    groups = [("main", view)]
    if task == "volume":
        groups.append(("corrected", df[df.subset == "primary"]))
        groups.append(("denominator", df[df.subset == "all"]))
    if split == "test" and task == "hop":
        groups.append(("without_label37", df[(df.book != 37) & (df.subset == "primary")]))
    for version, part in groups:
        for (subset, name, k), g in part.groupby(["subset", "method", "k"]):
            fields = ["complete", "fraction", "any", "words"]
            a = g[fields].mean().to_dict()
            b = g[fields].mul(g.n, axis=0).sum() / g.n.sum()
            output.append(
                dict(
                    version=version,
                    subset=subset,
                    method=name,
                    k=k,
                    books=len(g),
                    n=g.n.sum(),
                    **a,
                    **{"pooled_" + key: item for key, item in b.items()},
                )
            )
    write(tag, output)
    final = view[view.subset == "primary"].copy()
    final.to_csv(HOME / (tag + "_main.csv"), index=False)
    write(tag + "_by_book", final[final.k == 8].to_dict("records"))
    best = final[final.k == 8].groupby("method").complete.mean().sort_values(ascending=False)
    print(tag, best.head(18).round(5).to_dict(), flush=True)
    if verify is not None:
        stats = []
        # The two released title labels for Melville may access the same work.
        for k in CUTS:
            matrix = final[final.k == k].pivot(index="book", columns="method", values="complete")
            group = matrix.index.to_numpy()
            cluster = np.where(group == 37, 35, group)
            for name in verify:
                for control in matrix:
                    if control == name:
                        continue
                    delta = (matrix[name] - matrix[control]).to_numpy()
                    v, lo, hi = bootstrap(delta, cluster, n=5000)
                    stats.append(
                        dict(
                            method=name,
                            control=control,
                            k=k,
                            books=len(group),
                            clusters=len(set(cluster)),
                            complete=matrix[name].mean(),
                            baseline=matrix[control].mean(),
                            difference=v,
                            lo=lo,
                            hi=hi,
                            wins=int((delta > 0).sum()),
                            losses=int((delta < 0).sum()),
                        )
                    )
        write(tag + "_diff", stats)
    return best


if __name__ == "__main__":
    for job in sys.argv[1:]:
        task, part = job.split("-")
        compare(task, part, "prior", verify=("flow", "local", "mixed"))
