"""Two predictors per score, with and without the reply to its own prompt."""

import numpy as np

from .cress_store import address
from .guten import check
from .poppy_value import ROUNDS, Book, evaluate, fit, training

SHAPE = (2, 2, 2, 2)  # stage, absolute/centered, target, rounds
ORDER = ("before", "after")
LABELS = ("f1", "hit")


def formula(name):
    check(name in ("primary", "early", "late", "level", "relative"))
    return dict(
        primary=(slice(None), slice(None)),
        early=(slice(None), slice(0, 1)),
        late=(slice(None), slice(1, 2)),
        level=(slice(0, 1), slice(None)),
        relative=(slice(1, 2), slice(None)),
    )[name]


def score(raw, recipe="primary"):
    """Any common offset at a width cancels, including in the before/after innovation."""
    a, b = formula(recipe)
    check(raw.shape[1:] == SHAPE and np.isfinite(raw).all())
    return raw[:, :, a, :, b].mean((2, 4))


def train(books, available, output):
    y, w = training(books)
    x = np.vstack([q.x for q in books])
    mask = np.asarray(available)
    check(mask.shape == (x.shape[1],) and mask.dtype == bool and not mask.all() and mask.any())
    results = []
    for h in range(2):
        data = x[:, mask] if h == 0 else x
        models = []
        for i in range(4):
            model = fit(data, y[:, i], w)
            if output:
                filename = address("shared", f"model-{h}-{i}").with_suffix(".txt")
                model.save_model(str(filename))
            models.append(model)
        results.append(tuple(models))
    return results


def predict(models, x, mask):
    check(x.ndim == 2 and mask.shape == (x.shape[1],))
    result = np.empty((len(x), *SHAPE), "d")
    for h in range(2):
        data = x[:, mask] if h == 0 else x
        for i, model in enumerate(models[h]):
            result[:, h, i // 2, i % 2, :] = evaluate(model, data)
    check(len(ROUNDS) == 2 and np.isfinite(result).all())
    return result


def view(b, p, y, book, paid):
    check(p.shape == (len(b.x), len(paid)) and len(b.fields) == b.x.shape[1])
    fields = tuple(b.fields) + tuple("paid." + k for k in paid)
    check(len(fields) == len(set(fields)))
    obj = Book(book, np.column_stack([b.x, p]), fields, b.layout.sizes, y).audit()
    mask = np.arange(len(fields)) < len(b.fields)
    return obj, mask
