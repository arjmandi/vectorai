"""Shared word and evidence accounting. The scoring labels never enter a ranking."""

import numpy as np
import pandas as pd

from src.admission_proof import certificate, quotas
from src.data import RESULTS

from .common import write
from .hop_eval import Evidence
from .race_data import Volume, gold
from .word_limits import full_labels

CAPS = {
    "single": ((1024,), True),
    "nested": ((256, 512, 1024, 1536), True),
    "independent": ((256, 512, 1024, 1536), False),
}
MEASURES = ("complete", "fraction", "reward", "words", "shown", "lost", "empty")
READERS = ("full", "full_large", "quarter_local", "quarter_blend", "full_blend")


def display(priority, cost, mode):
    cap, locked = CAPS[mode]
    # The observation bounds coincide everywhere. No review is possible or needed.
    x = np.ascontiguousarray(priority, "d")
    r = certificate(cost, np.ones((len(x), 1), "i"), x, x, x, cap, locked)
    if r.paid.any():
        raise ValueError("Unexpected review")
    return r.show


class Panel(Volume):
    def __init__(self, j):
        super().__init__(j)
        y = gold(j)
        self.meta = e = Evidence(self.x, y)
        groups = e.subsets("volume")
        self.subsets = (
            {k: v for k, v in groups.items() if k not in ("strict", "all")} if j != 37 else {}
        )
        self.subsets.update(corrected=e.aligned, denominator=np.ones(self.n, bool))
        labels = full_labels(self.x, y)
        self.required = e.needed[:, None]
        self.cost = self.words[self.ids]
        self.hit = labels["hits"][np.arange(self.n)[:, None], self.ids]
        assert np.array_equal(e.needed, labels["needed"])

    def values(self, show, mode):
        cap, lock = CAPS[mode]
        words = quotas(self.cost, cap, show, lock)
        found = np.bitwise_count(np.bitwise_or.reduce(self.hit[:, None, :] * show, axis=2))
        drop = np.zeros_like(words)
        drop[:, 1:] = (show[:, :-1] & ~show[:, 1:]).sum(-1)
        return dict(
            complete=found == self.required,
            fraction=found / self.required,
            words=words,
            shown=show.sum(2),
            empty=words == 0,
            lost=drop,
        )

    def development(self, priority, mode):
        if self.j not in range(16, 24):
            raise ValueError("Only validation can choose")
        v = self.values(display(priority, self.cost, mode), mode)
        subset = self.subsets["primary"]
        score = {k: x[subset].mean() for k, x in v.items()}
        return dict(
            book=self.j,
            n=int(subset.sum()),
            mode=mode,
            **score,
            reward=score["complete"] + 0.5 * score["fraction"],
        )

    def grade(self, show, mode, name):
        values = self.values(show, mode)
        for group, mask in self.subsets.items():
            if not mask.any():
                continue
            live = self.meta.aligned & ((self.j != 37) or (group == "corrected"))
            means = {}
            for key, vals in values.items():
                if key in ("complete", "fraction"):
                    vals = vals * live[:, None]
                means[key] = vals[mask].mean(0)
            for i, b in enumerate((*CAPS[mode][0], 0)):
                record = {k: x[i] if b else x.mean() for k, x in means.items()}
                yield dict(
                    book=self.j,
                    subset=group,
                    mode=mode,
                    method=name,
                    cap=b,
                    n=mask.sum(),
                    **record,
                    reward=record["complete"] + 0.5 * record["fraction"],
                )


def reference(part, source="admission", names=READERS):
    frame = pd.read_csv(RESULTS / f"{source}_{part}_books.csv")
    mask = frame.method.isin(names)
    return frame[mask][["book", "subset", "mode", "method", "cap", "n", *MEASURES]]


def summarize(rows, tag, contrasts, others=()):
    local = pd.DataFrame(rows)
    write(tag + "_books", local.to_dict("records"))
    whole = pd.concat([local, *others], ignore_index=True)
    by = ["mode", "subset", "cap"]
    if whole.duplicated([*by, "book", "method"]).any():
        raise ValueError("Duplicate method")
    results = whole.groupby([*by, "method"], as_index=False).agg(
        {**{k: "mean" for k in MEASURES}, "book": "count", "n": "sum"}
    )
    write(tag, results.to_dict("records"))
    diffs = []
    keep = ("complete", "fraction", "reward")
    rng = np.random.default_rng(9541)
    for (mode, sub, b), panel in whole.groupby(by):
        if (
            sub not in ("primary", "denominator", "corrected", "hop4")
            or b != 0
            and sub != "primary"
        ):
            continue
        data = {k: v.sort_values("book").set_index("book") for k, v in panel.groupby("method")}
        plans = contrasts(mode, sub, b)
        reps = {}
        for name, other in dict.fromkeys(plans):
            if name == other or name not in data or other not in data:
                continue
            a, c = data[name], data[other]
            if not a.index.equals(c.index) or not np.array_equal(a.n, c.n):
                raise ValueError("Unmatched cohorts")
            points = (a[list(keep)] - c[list(keep)]).to_numpy()
            n = len(points)
            if n not in reps:
                take = rng.integers(n, size=(5000, n))
                weights = np.zeros((len(take), n))
                np.add.at(weights, (np.arange(len(take))[:, None], take), 1.0 / n)
                reps[n] = weights
            low, high = np.quantile(reps[n] @ points, [0.025, 0.975], axis=0)
            for i, key in enumerate(keep):
                x = points[:, i]
                leave = (x.sum() - x) / max(1, n - 1)
                diffs.append(
                    dict(
                        mode=mode,
                        subset=sub,
                        cap=b,
                        method=name,
                        base=other,
                        metric=key,
                        difference=x.mean(),
                        low=low[i],
                        high=high[i],
                        titles=n,
                        positive=int((x > 1.0e-12).sum()),
                        tie=int((abs(x) <= 1.0e-12).sum()),
                        removed_low=leave.min(),
                        removed_high=leave.max(),
                    )
                )
    write(tag + "_diff", diffs)
    return results
