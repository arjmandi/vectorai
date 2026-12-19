"""Cross-fit the two possible outcomes of buying sentence review on a given title."""

import sys
import zlib
from time import perf_counter

import numpy as np
import orjson
from catboost import CatBoostClassifier

from src.two_linear import Linear
from src.two_refine import OBSERVED
from src.two_titles import collapse
from src.two_worth import offers
from src.twowiki import HOME

from .common import write
from .two_titles import part, tasks, train


def feature_table(release):
    begin = perf_counter()
    linear = Linear.load(release)
    memory = orjson.loads(zlib.decompress((HOME / f"observed-{release}.zlib").read_bytes()))
    x, valid, obs, label, cheap, blocks, possible = [], [], [], [], [], [], []
    for q, key in tasks("stack", release=release):
        names = {t for t, _ in key}
        titles, articles = collapse(q)
        chosen = [t for t in titles if t in names]
        lines = [a for t, a in zip(titles, articles, strict=True) if t in names]
        if len(chosen) != len(names) or len(names) < 2:
            continue
        x.append(linear.coordinates(q.question, chosen, lines))
        fast = offers(q.question, chosen, lines, linear, memory, True)
        for a in fast:
            valid.extend([part(q) < 19] * a.lines)
            obs.append(a.features)
            blocks.append(a.lines)
            label.extend((a.name, i) in key for i in range(a.lines))
            needed = {i for t, i in key if t == a.name}
            cheap.append(set(a.picked) == needed)
            possible.append(all(0 <= j < a.lines for j in needed))
    x = np.vstack(x)
    with np.load(HOME / f"level-{release}.npz") as f:
        if not np.array_equal(f["y"], label):
            raise ValueError("Check split labels")
        a = f["x"]
    full = np.asfortranarray(np.column_stack((a[:, :-OBSERVED], x, a[:, -OBSERVED:])))
    print("assembled", release, len(obs), full.shape, perf_counter() - begin, flush=True)
    y = np.array(label, "i")
    valid = np.array(valid, bool)
    estimates = np.empty(len(y))
    for hold in [valid, ~valid]:
        part_model = CatBoostClassifier(
            loss_function="Logloss",
            iterations=250,
            depth=6,
            learning_rate=0.125,
            thread_count=2,
            random_seed=188185,
            allow_writing_files=False,
            verbose=100,
        )
        part_model.fit(full[~hold], y[~hold])
        estimates[hold] = part_model.predict(
            full[hold], prediction_type="RawFormulaVal", thread_count=2
        )
    answer = estimates > 1.0
    idx = 0
    better = []
    for n in blocks:
        stop = idx + n
        answer[idx + estimates[idx:stop].argmax()] = True
        better.append(np.array_equal(answer[idx:stop], y[idx:stop]))
        idx = stop
    if idx != len(y):
        raise ValueError("Incomplete grouping")
    first = np.array(cheap)
    # A missing location makes the original set impossible even if some marks are present.
    second = np.asarray(better) & np.asarray(possible)
    return np.array(obs, "f", order="F"), first, second


def fit(release):
    data, first, second = feature_table(release)
    results = []
    for name, y in (("fast", ~first), ("help", ~first & second), ("hurt", first & ~second)):
        model = train(data, y.astype("i"), f"decision-{name}-{release}", 140, 5, 0.092, 196332)
        results.append(model)
    write(f"twowiki_decision_{release}", results)
    print(release, len(data), first.mean(), second.mean(), flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        fit(job)
