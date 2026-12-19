"""Learn the score of a natural opening from intact training documents."""

import csv
import hashlib
import random
from collections import defaultdict
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier

from src.data import RESULTS
from src.fact_labels import bare
from src.lead import WIDTH, Penalty, cues, literal, logits

from .common import write
from .fact_data import WORK, article_records

SEED = 41732
MODEL = WORK / "lead.cbm"


def material():
    book = {}
    for _, title, lines, _ in article_records("fit"):
        if title not in book and lines and lines[0].strip():
            book[title] = tuple(lines)
    return list(book.items())


def partition(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest(), "big") % 20


class Pool:
    def __init__(self, examples, seed=SEED):
        if len(examples) < 2 or len({t for t, _ in examples}) != len(examples):
            raise ValueError("Check negative titles")
        self.examples = examples
        self.rng = random.Random(seed)
        self.index = defaultdict(list)
        for i, (name, _) in enumerate(examples):
            for token in sorted(set(bare(name).split())):
                self.index[token].append(i)

    def sample(self, i, related=False):
        if related:
            candidates = [
                v for t in bare(self.examples[i][0]).split() if len(v := self.index[t]) > 1
            ]
            if candidates:
                group = min(candidates, key=len)
                j = self.rng.choice(group)
                while j == i:
                    j = self.rng.choice(group)
                return j
        j = self.rng.randrange(len(self.examples) - 1)
        return j + (j >= i)

    def introduction(self, i, related):
        return self.examples[self.sample(i, related)][1][0]

    def rows(self):
        for i, (name, lines) in enumerate(self.examples):
            yield cues(name, lines[0]), 1
            if len(lines) > 1:
                yield cues(name, self.rng.choice(lines[1:])), 0
            for related in (False, True):
                yield cues(name, self.introduction(i, related)), 0

    def validation(self):
        for i, (name, lines) in enumerate(self.examples):
            for d in range(WIDTH):
                pre = tuple(self.introduction(i, (i + j) % 2 == 0) for j in range(d))
                yield name, pre + lines


def metric(offsets):
    a = np.asarray(offsets).reshape((-1, WIDTH))
    r = np.mean(a == np.arange(WIDTH), axis=0)
    return dict(
        n=len(a),
        false_clean=int(np.count_nonzero(a[:, 0])),
        clean=r[0],
        one=r[1],
        two=r[2],
        three=r[3],
        mean=float(r[1:].mean()),
    )


def grid(scores):
    for skip in range(11):
        for unit in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
            p = Penalty(float(skip), unit)
            d = np.arange(WIDTH)
            picks = np.argmax(scores - p.skip * (d > 0) - p.unit * d, axis=1)
            yield dict(skip=skip, unit=unit, **metric(picks))


def choose(grid_rows):
    eligible = [r for r in grid_rows if r["false_clean"] * 200 <= r["n"]]
    if not eligible:
        return None
    return min(eligible, key=lambda r: (-r["mean"], r["false_clean"], r["skip"], r["unit"]))


def fit():
    start = perf_counter()
    train = []
    hold = []
    for article in material():
        (train if partition(article[0]) else hold).append(article)
    print("prepared", len(train), len(hold), flush=True)
    data = np.asarray([(*x, y) for x, y in Pool(train).rows()], "f")
    print("examples", data.shape, flush=True)
    net = CatBoostClassifier(
        iterations=160,
        depth=6,
        learning_rate=0.1,
        random_seed=SEED,
        thread_count=1,
        loss_function="Logloss",
        allow_writing_files=False,
        verbose=False,
    )
    net.fit(data[:, :-1], data[:, -1])
    net.save_model(str(MODEL))
    keep = list(Pool(hold).validation())
    values = logits(net, keep)
    menu = list(grid(values))
    write("lead_prices", menu)
    base = metric([literal(t, a) for t, a in keep])
    win = choose(menu)
    summary = dict(
        titles=len(train),
        rows=len(data),
        columns=data.shape[1] - 1,
        positives=int(data[:, -1].sum()),
        controls=len(hold),
        seed=SEED,
        file_bytes=MODEL.stat().st_size,
        sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        seconds=perf_counter() - start,
    )
    write("lead_model", [summary])
    label = dict(method="literal", skip="", unit="", **base)
    choice = dict(method="model", **win) if win else label.copy()
    write("lead_selection", [choice, label])
    print("validation", choice, label, flush=True)


def restore():
    with (RESULTS / "lead_selection.csv").open() as f:
        selected = next(csv.DictReader(f))
    with (RESULTS / "lead_model.csv").open() as f:
        expect = next(csv.DictReader(f))["sha256"]
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != expect:
        raise ValueError("Classifier has changed")
    net = CatBoostClassifier(thread_count=1)
    net.load_model(str(MODEL))
    if selected["method"] == "literal":
        return net, None
    return net, Penalty(float(selected["skip"]), float(selected["unit"]))


if __name__ == "__main__":
    fit()
