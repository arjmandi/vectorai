"""Cross-fit score models on other works. Publish the numerical forecasts for replay."""

import csv
import sys
from time import perf_counter

import numpy as np

from src.cube_decision import fixed
from src.cube_features import Message, Screen
from src.cube_models import (
    MODELS,
    after,
    design,
    learn,
    recover,
    split_blocks,
    targets,
    train_follow,
)
from src.cube_table import read
from src.data import RESULTS, key
from src.vertex_study import verify

from .common import write
from .cube_grade import checked
from .turn_score import unknown


def sources(phase, table):
    """The assessor controls the literal text. Access by learners is separately counted."""
    by_key = {case.key: (case, obs) for case, obs in checked(phase)}
    if set(by_key) != set(table.item):
        raise ValueError("Unexpected replies")
    cases = [by_key[t][0] for t in table.item]

    def get(i, s):
        r = by_key[table.item[i]][1][s]
        a = Message(r["text"], int(r["generated"]), unknown(r["text"]))
        if (
            a.generated != table.output[i, s]
            or a.abstained != table.unknown[i, s]
            or r["tokens"] != table.price[i, s]
        ):
            raise ValueError("Changed reply or request")
        return a

    with (RESULTS / f"cube_{phase}_responses.csv").open(newline="") as src:
        for r in csv.DictReader(src):
            a = by_key[int(r["item"])][1][int(r["mask"])]
            if key(a["text"]) != r["digest"]:
                raise ValueError("Different text in grading and prediction")
    return cases, get


def features(cases, table):
    clocks, screens = [], []
    for case, fee in zip(cases, table.price, strict=True):
        tic = perf_counter()
        screen = Screen(case.question, case.docs, case.positions, fee)
        built = perf_counter()
        screens.append(screen)
        clocks.append(dict(item=case.key, book=case.book, common=built - tic))
    features = {}
    for kind in MODELS:
        rows = []
        for i, screen in enumerate(screens):
            tic = perf_counter()
            rows.append(np.asarray(design(screen, kind), dtype=np.float32))
            clocks[i][kind] = perf_counter() - tic
        features[kind] = np.stack(rows)
    return screens, features, clocks


def field_models(g, feature, train, test, f1):
    output, readings = {}, []
    for kind in MODELS:
        record = feature[kind]
        _, window, width = record.shape
        y = targets(f1, kind)
        if y.shape != (len(train), window):
            raise ArithmeticError("Wrong number of answers")
        pred, metrics = learn(record[train].reshape(-1, width), y, record[test].reshape(-1, width))
        output[kind] = pred.reshape((len(test), window))
        readings.append(
            dict(
                group=g,
                train=len(train),
                test=len(test),
                task=kind,
                **metrics,
                visible=0,
                features_s=0.0,
                solve_s=0.0,
                training_features_s=0.0,
            )
        )
    return output, readings


def run(phase):
    verify("CUBE-LEARN.sha256")
    verify(f"CUBE-{phase.upper()}-REPLIES.sha256")
    table = read(phase)
    cases, obtain = sources(phase, table)
    screens, feature, clocks = features(cases, table)
    fits, fields, follow = [], [], []
    menus, done = [], set()
    for g, train, test in split_blocks(table.book, phase == "pilot"):
        if done & set(test):
            raise ArithmeticError("A question was predicted twice")
        start = perf_counter()
        y = table.grades[train].astype(float)
        forecast, info = field_models(g, feature, train, test, y)
        fits.extend(info)
        values = recover(forecast)
        choices = fixed([screens[i] for i in test], values)
        for j, i in enumerate(test):
            menus.append(
                dict(
                    item=table.item[i], book=table.book[i], **{k: v[j] for k, v in choices.items()}
                )
            )
        tic = perf_counter()
        x2, y2 = train_follow(
            [screens[i] for i in train], y, lambda i, s, rows=train: obtain(rows[i], s)
        )
        training_s = perf_counter() - tic
        opened = []

        def observe(i, s, rows=test, log=opened):
            log.append((i, s))
            return obtain(rows[i], s)

        second = after(
            [screens[i] for i in test], table.price[test], values["field"], observe, x2, y2
        )
        if opened != list(enumerate(second.index)):
            raise ValueError("An unpurchased answer was used in prediction")
        fits.append(
            dict(
                group=g,
                train=len(train),
                test=len(test),
                task="follow",
                **second.predict_cost,
                training_features_s=training_s,
            )
        )
        for j, i in enumerate(test):
            base = dict(item=table.item[i], book=table.book[i], group=g)
            for task, pred in forecast.items():
                fields.append(
                    dict(
                        **base,
                        task=task,
                        width=pred.shape[1],
                        **{
                            f"x{k}": v
                            for k, v in enumerate(np.pad(pred[j], (0, 32 - pred.shape[1])))
                        },
                    )
                )
            follow.append(
                dict(
                    **base,
                    first=second.index[j],
                    abstain=int(second.seen[j]),
                    **{f"gain{k}": v for k, v in enumerate(second.gain[j])},
                )
            )
        done.update(test)
        print(
            phase, g, len(train), len(test), len(done), round(perf_counter() - start, 3), flush=True
        )
    if done != set(range(table.n)):
        raise ValueError("Missing out-of-fold predictions")
    write(f"cube_{phase}_fixed", menus)
    for suffix, rows in zip(
        ("overhead", "models", "forecast", "follow"), (clocks, fits, fields, follow), strict=True
    ):
        write(f"cube_{phase}_{suffix}", rows)


if __name__ == "__main__":
    run(sys.argv[1])
