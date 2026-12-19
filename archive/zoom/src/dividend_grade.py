"""Grade a new quotation at one predetermined address. Full grades and reference stay fixed."""

from dataclasses import replace

import numpy as np

from .beacon import require


def replace_quote(book, rank, quote, raw, original=False):
    n = book.n
    i = np.arange(n)
    quote.valid(n)
    require(
        np.array_equal(quote.coords[:, 0], rank)
        and np.array_equal(quote.metrics[:, 2], book.truth[i, 2 * rank])
        and raw.shape == (n, 8, 7),
        "Wrong answer origin",
    )
    value = book.quality.copy()
    # The three original blocks record binary64. Design and transfer record binary32.
    value[i, 2 * rank] = quote.metrics[:, 1].astype("d" if original else "f")
    same = book.same.copy()
    same[i, 2 * rank] = (book.winner == rank) & (raw[i, rank, :2] == quote.coords[:, 1:]).all(1)
    return replace(book, quality=value, same=same)


def calibration(book, rank, values):
    i = np.arange(book.n)
    old = book.quality[i, 2 * rank]
    improvement = book.quality[i, 2 * rank + 1] - old
    source = book.truth[i, 2 * rank]
    target = dict(
        short=1.0 - old,
        gain=np.maximum(improvement, 0.0),
        harm=np.maximum(-improvement, 0.0),
        net=improvement,
    )
    preds = dict(**values, net=values["gain"] - values["harm"])
    require(source.any() and set(preds) == set(target), "Missing correct answers")
    rows = []
    for label, y in target.items():
        score = preds[label][source]
        gap = score - y[source]
        rows.append(
            dict(
                label=label,
                n=len(y),
                support=int(source.sum()),
                actual=y[source].mean(),
                estimate=score.mean(),
                bias=gap.mean(),
                square=(gap**2).mean(),
                constant=y[source].var(),
            )
        )
    return rows
