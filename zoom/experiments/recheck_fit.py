"""Learn on tune. Full observations are here for targets and observed-rival examples only."""

import argparse
import csv
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier

from src.data import CACHE, RESULTS
from src.edge_data import digest
from src.outside_data import KINDS, STAGES, WIDTHS
from src.rank_motion import observed
from src.recheck import TASKS, Probe, Screen, classes, scores
from src.recovery import Context
from src.vertex_study import verify

from .common import write
from .outside_tables import Review, read

ROOT = CACHE / "recheck"
READERS = ("original", *KINDS)
ALL = (*TASKS, "pair")


def responses(panel, kind):
    for w in WIDTHS:
        reply = read(panel, kind, w)
        for depth in (12,) if kind == "original" else STAGES:
            yield Probe(kind, w, depth), reply[depth]


def first_reply(c, reply):
    y = np.zeros((c.n, 17), "d")
    r, a = c.r, c.first
    z = reply.scores[r, a]
    if z.shape[1] not in (5, 17):
        raise ValueError("Check opening columns")
    y[:, 2 : z.shape[1]] = z[:, 2:]
    y[:, 0], y[:, 1] = reply.begin[r, a], reply.end[r, a]
    return y


class Teacher:
    def __init__(self, review):
        self.review = review
        self.c = c = Context(review.a)
        np.testing.assert_array_equal(c.order, review.order)
        self.full = f = np.asarray(review.orig.scores[:, :, :5], "d")
        self.rank = scores(c.a["prior"], f)
        self.win = b = self.rank.argmax(1)
        self.indicator = b[:, None] == np.arange(8)
        self.full_quote = f[c.r, c.first, :2].astype(int)
        self.path = observed(self.rank, 2 * c.a["head"][:, :, 2])[0][:, :, 1, 0]
        np.testing.assert_allclose(self.path.sum(1), 1)
        np.testing.assert_array_equal(review.money(384), c.full)

    def inputs(self, probe, reply):
        return Screen(self.c, probe, first_reply(self.c, reply))

    def outcomes(self, x):
        if self.review.panel != "tune":
            raise ValueError("Only tune may train the controller")
        same = np.all(x.short[:, :2] == self.full_quote, axis=1)
        missing = np.ones_like(self.indicator)
        missing[self.c.r, self.c.first] = ~same
        return missing, same


def examples(t, screens, task):
    if task not in ALL or t.review.panel != "tune":
        raise ValueError("Wrong task or split")
    c = t.c
    features, labels = [], []
    for x in screens:
        missing, same = t.outcomes(x)
        if task == "pair":
            i, j = np.nonzero(np.arange(8)[None, :] != c.first[:, None])
            features.append(x.challenge(i, j, t.full[i, j]))
            labels.append(classes(c.first[i], same[i], t.win[i], j))
        else:
            features.append(x.inputs(task == "blind"))
            target = (
                t.path if task == "path" else (t.review.hit if task == "label" else t.indicator)
            )
            labels.append((missing * target).ravel())
    a, y = np.concatenate(features), np.concatenate(labels)
    if len(a) != len(y) or not np.isfinite(a).all() or not np.isfinite(y).all():
        raise ValueError("Invalid training rows")
    if task == "pair":
        np.testing.assert_array_equal(np.unique(y), np.arange(4))
        return a, y.astype("i")
    if y.min() < -1e-10 or y.max() > 1 + 1e-10 or not 0 < y.mean() < 1:
        raise ValueError("Check probabilities")
    return a, np.clip(y, 0, 1).astype(float)


def learn(x, y, task, iterations=168):
    model = CatBoostClassifier(
        iterations=iterations,
        depth=5,
        learning_rate=0.087,
        border_count=64,
        l2_leaf_reg=4.0,
        thread_count=2,
        loss_function="MultiClass" if task == "pair" else "CrossEntropy",
        random_seed=673301,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(x, y)
    return model


def file(kind, task):
    if kind not in READERS or task not in ALL:
        raise ValueError("Unknown estimator")
    return ROOT / f"{kind}-{task}.cbm"


def fit(kind):
    verify("RECHECK-PLAN.sha256")
    verify("OUTSIDE-PRICES.sha256")
    ROOT.mkdir(exist_ok=True, parents=True)
    t = Teacher(Review("tune"))
    screens = [t.inputs(p, r) for p, r in responses("tune", kind)]
    rows = []
    for task in ALL:
        start = perf_counter()
        x, y = examples(t, screens, task)
        began = perf_counter()
        model = learn(x, y, task)
        stop = perf_counter()
        path = file(kind, task)
        model.save_model(str(path))
        share = {f"class{k}": float((y == k).mean()) if task == "pair" else -1.0 for k in range(4)}
        rows.append(
            dict(
                kind=kind,
                task=task,
                questions=t.c.n,
                openings=len(screens),
                examples=len(y),
                inputs=x.shape[1],
                target=float(y.mean()) if task != "pair" else -1.0,
                **share,
                features_s=began - start,
                fit_s=stop - began,
                bytes=path.stat().st_size,
                sha256=digest(path),
            )
        )
        print(kind, task, x.shape, round(stop - start, 3), flush=True)
        del x, y, model
    write("recheck_fit_" + kind, rows)


def restore(kind, task):
    path = file(kind, task)
    verify("RECHECK-FIT-" + kind.upper() + ".sha256")
    with (RESULTS / f"recheck_fit_{kind}.csv").open() as f:
        (row,) = [row for row in csv.DictReader(f) if row["task"] == task]
    if digest(path) != row["sha256"] or row["kind"] != kind:
        raise ValueError("Invalid estimator")
    return CatBoostClassifier().load_model(str(path))


def compare(tree, features):
    if not np.array_equal(tree.classes_, np.arange(4)):
        raise ValueError("Expected the four comparison outcomes")
    return tree.predict_proba(features, thread_count=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=READERS)
    fit(p.parse_args().kind)
