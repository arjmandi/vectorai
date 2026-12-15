"""Learn local observations only from development papers. No test references or forecasts."""

import time

import numpy as np

from src.clause_data import CACHE, ROOT, read
from src.marker_channel import PRIORS, binned, estimate, features, forecast, revise
from src.obligation import folds

from .common import write
from .marker_inputs import AREA, cache

MODEL = ROOT / "output" / "marker-channel.npz"
DEV = AREA / "predictions-dev.npz"
SPEC = ROOT / "output" / "marker-rules.json"


def stored(file):
    with np.load(file) as h:
        return dict(h)


def full_paid(book):
    # The checkpoint's average is a per-marker statistic. Never return the document verdict.
    with np.load(CACHE / f"external-{book.name}.npz") as f:
        return f["score"].astype(float).ravel()


def run():
    book = read("dev")
    data = stored(cache("dev"))
    y = book.marks().marked.ravel()
    paid = full_paid(book)
    x = features(book, data)
    split = np.repeat(folds(book.text), np.diff(book.ptr) * len(book.keys))
    rows = []
    out = {}
    for i in [*range(5), -1]:
        t = time.perf_counter()
        train = split != i
        model, trace = estimate(x.take(train), y[train], paid[train])
        if i >= 0:
            keep = ~train
            profile = x.take(keep)
            pred = forecast(profile, model)
            pred["continuous"] = revise(profile, model, paid[keep])
            for k in PRIORS:
                pred[k + "_binned"] = binned(pred[k], pred["yes"], pred["no"], paid[keep])
            for name, v in pred.items():
                if name not in out:
                    out[name] = np.full((len(y), *v.shape[1:]), np.nan)
                out[name][keep] = v
        else:
            np.savez(MODEL, **model)
        seconds = time.perf_counter() - t
        print(i, train.sum(), len(trace), round(seconds, 2), flush=True)
        for report in trace:
            rows.append(
                dict(
                    group=i, training=train.sum(), heldout=(~train).sum(), seconds=seconds, **report
                )
            )
        write("marker_fit", rows)
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ArithmeticError("Unfilled forecast")
    np.savez(DEV, **out)


if __name__ == "__main__":
    run()
