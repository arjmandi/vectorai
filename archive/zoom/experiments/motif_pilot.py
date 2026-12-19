"""Reproduce the preliminary training and development diagnostics. No new test labels."""

import numpy as np

from src.connections import Dictionary
from src.fragment_rank import marks
from src.motifs import truth

from .common import write
from .motif_data import location
from .motif_fit import prediction
from .race_data import Volume
from .volume_data import gold, titles


def collect(j, part):
    if part not in ("train", "val") or j not in titles(part):
        raise ValueError("This is an explanatory diagnostic on earlier books")
    v = Volume(j)
    g = gold(j)
    d = Dictionary.build(v.x["docs"])
    if part == "val":
        with np.load(location(j)) as a, np.load(prediction(j)) as f:
            keep = a["keep"]
            guesses = f["common"]
    for u, h, k in zip(*marks(g, v.ids), strict=True):
        if k < 2:
            continue
        required = [g["aligned"][t][0] for t in g["target"][u]]

        def solved(value, h=h, k=k):
            return int(h[np.argsort(-value, kind="stable")[:32]].sum() == k)

        score = v.prior[u]
        baseline = solved(score)
        row = dict(book=j, k=int(k), prior=baseline)
        w = np.asarray((d.count[required] > 0).sum(0)).ravel()
        common = np.flatnonzero(w == k)
        row["has"] = bool(len(common))
        best = None
        if part == "train":
            if len(common):
                best = common[d.df[common].argmin()]
        else:
            c, _, _ = truth(d.count, keep[u], required)
            order = np.argsort(-guesses[u], kind="stable")
            lead = keep[u, order[0]]
            first = d.count[v.ids[u], lead].toarray().ravel() > 0
            row.update(
                proposed=c.any(),
                guess=c[order[0]],
                three=c[order[:3]].any(),
                forced=solved(score + 30 * first),
            )
            if c.any():
                best = keep[u, np.argmin(np.where(c, d.df[keep[u]], 1.0e9))]
        target = baseline
        if best is not None:
            inside = d.count[v.ids[u], best].toarray().ravel() > 0
            target = solved(score + 30 * inside)
        yield dict(**row, oracle=target)


def main():
    rows = []
    for part in ("train", "val"):
        a = [line for j in titles(part) for line in collect(j, part)]
        for k in (2, 3, 4):
            group = [line for line in a if line["k"] == k]
            rows.append(
                dict(
                    part=part,
                    k=k,
                    n=len(group),
                    **{
                        name: sum(bool(t[name]) for t in group) if name in group[0] else None
                        for name in (
                            "prior",
                            "has",
                            "proposed",
                            "guess",
                            "three",
                            "forced",
                            "oracle",
                        )
                    },
                )
            )
    write("motif_diagnostics", rows)


if __name__ == "__main__":
    main()
