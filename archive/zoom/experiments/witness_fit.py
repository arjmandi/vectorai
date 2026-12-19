"""Learn teacher membership. All targets for fitting are functions of old transcripts alone."""

import sys
from time import perf_counter as clock

import numpy as np
from catboost import CatBoostClassifier

from src.audit_order import needed
from src.audit_policy import header
from src.rank_forecast import observations, opening

from .common import write
from .witness_data import DEV, SAVE, read

GOALS = {"point": (1, False), "three": (3, False), "arc": (1, True), "arc3": (3, True)}
DYNAMIC = ("later", "beat")


def sample(c):
    a = c.a
    initial = opening(a)
    n, m = initial.shape
    row = np.arange(n)
    at = initial[:, 0]
    outcome = {
        label: needed(c.path if continuous else c.path[:, :, :1], k)
        for label, (k, continuous) in GOALS.items()
    }
    for kind in ("seen", "blind"):
        reply = c.raw[row, at, :5] if kind == "seen" else None
        i, j, x = observations(a, initial, reply)
        yield (
            kind,
            x,
            {kind + "_" + label: goal[i, j].astype("f") for label, goal in outcome.items()},
        )
    features = []
    goals = []
    rank = np.argsort(initial, axis=1)
    for depth in (1, 2, 4):
        current = np.where(rank < depth, c.score, -np.inf).argmax(1)
        i, j, x = observations(a, header(a, current), c.raw[row, current, :5])
        new = rank[i, j] >= depth
        winner = c.score[i, current[i]]
        beats = (c.score[i, j] > winner) | ((c.score[i, j] == winner) & (j < current[i]))
        goals.append(np.column_stack([outcome["point"][i, j], beats])[new])
        features.append(x[new])
    y = np.vstack(goals)
    yield (
        "dynamic",
        np.vstack(features),
        {name: y[:, k].astype("f") for k, name in enumerate(DYNAMIC)},
    )


def model(key, split="all"):
    return CatBoostClassifier().load_model(str(SAVE / (split + "_" + key + ".cbm")))


def run():
    SAVE.mkdir(exist_ok=True, parents=True)
    records = []
    tasks = (*DEV, "tune")
    sources = {x: {g: (p, q) for g, p, q in sample(read(x))} for x in tasks}
    for split in (*DEV, "all"):
        for family in ("blind", "seen", "dynamic"):
            samples = [sources[t][family] for t in tasks if t != split]
            x = np.vstack([s[0] for s in samples])
            for label in samples[0][1]:
                y = np.concatenate([s[1][label] for s in samples])
                if not (x.shape[0] == len(y) and 0 < y.mean() < 1):
                    raise ValueError("Missing teacher examples")
                tree = CatBoostClassifier(
                    iterations=144,
                    depth=5,
                    learning_rate=0.087,
                    border_count=64,
                    l2_leaf_reg=4.0,
                    thread_count=2,
                    loss_function="CrossEntropy",
                    random_seed=215147,
                    verbose=False,
                    allow_writing_files=False,
                )
                begin = clock()
                tree.fit(x, y)
                end = clock()
                p = SAVE / (split + "_" + label + ".cbm")
                tree.save_model(str(p))
                np.testing.assert_array_equal(
                    tree.predict(x[:100]), model(label, split).predict(x[:100])
                )
                records.append(
                    dict(
                        held=split,
                        role=family,
                        model=label,
                        n=len(y),
                        positive=int(y.sum()),
                        features=x.shape[1],
                        seconds=end - begin,
                        bytes=p.stat().st_size,
                    )
                )
                write("witness_fit", records)
                print(split, label, len(y), round(end - begin, 2), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["train"]:
        raise ValueError("Use train")
    run()
