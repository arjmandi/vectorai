"""Choose only on the eight earlier development editions, with out-of-fold inputs."""

from collections import defaultdict

import numpy as np

from src.edge_data import digest
from src.flock_input import saved
from src.flock_view import (
    FIXED,
    HISTORY,
    HYBRID,
    METHODS,
    candidates,
    chosen,
    display,
    extra,
    posterior,
)
from src.reciprocal_grade import Labels
from src.reciprocal_view import PRICES
from src.vertex_study import verify

from .common import write
from .rooted_data import files, load, tab
from .volume_data import gold


def reader(split):
    for k in ("PLAN", "FIT-CODE", "VAL", "RECORD", "COMPARE", "SELECT-CODE"):
        verify(f"FLOCK-{k}.sha256")
    if split == "test":
        for tag in ("TEST", "SELECT", "READ-CODE"):
            verify(f"FLOCK-{tag}.sha256")
    for (b, item), row in zip(files(split).items(), tab("flock_" + split), strict=True):
        if (
            b != int(row["book"])
            or digest(saved(b)) != row["sha256"]
            or int(row["fold"]) != (b % 4 if split == "val" else -1)
        ):
            raise ValueError("Check fold and forecast")
        x = load(b, item)
        with np.load(saved(b)) as z:
            t = {k: z[k] for k in z.files}
        ids = t["ids"]
        if not np.array_equal(ids, np.flatnonzero([len(p.split()) >= 30 for p in x.docs])):
            raise ArithmeticError("Wrong universe")
        a = t["score"]
        if not np.array_equal(ids[np.argsort(-a, axis=1, kind="stable")[:, :512]], t["incoming"]):
            raise ArithmeticError("Saved score precision issue")
        yield b, x, t


def summary(ref, vis):
    values = ref.grade(vis)[:, :2]
    all_ = ref.mapped
    special = all_ & (ref.need == 4)
    if not special.any():
        raise ValueError("Missing test")
    c, v = values[all_].mean(0)
    a, u = values[special].mean(0)
    return dict(complete=c, fraction=v, four=a, coverage=u, utility=(c + a + 0.5 * (v + u)) / 2)


def select(task, params=None):
    rows = []
    for b, x, t in reader("val"):
        r = Labels.from_edition(x, gold(b))
        if task == "alpha":
            models = candidates(t)
        elif task == "hybrid":
            models = extra(
                t,
                {
                    "batch": posterior(t, True)["batch"],
                    "online": posterior(t, False)["online"],
                    "single": {0: t["probability"]},
                },
                params,
            )
        elif task == "price":
            models = {name: dict.fromkeys(PRICES, v) for name, v in chosen(t, params).items()}
        else:
            raise ValueError("No grid")
        for name, grid in models.items():
            for value, w in grid.items():
                if task == "price":
                    _, path, _ = display(t, w, r.words, value)
                else:
                    path = t["ids"][np.argsort(-np.log(w), axis=1, kind="stable")[:, :32]]
                rows.append(
                    dict(book=b, task=task, method=name, parameter=value, **summary(r, path))
                )
        print(task, b, len(rows), flush=True)
    by_name = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_name[row["method"]][row["parameter"]].append(row["utility"])
    if any(len(v) != 8 for a in by_name.values() for v in a.values()):
        raise ArithmeticError("Lost titles")
    result = {k: max(sorted(a), key=lambda p: np.mean(a[p])) for k, a in by_name.items()}
    return result, rows


def main():
    a, one = select("alpha")
    if set(a) != set(FIXED + HISTORY):
        raise ArithmeticError("Missing method")
    b, two = select("hybrid", a)
    if set(b) != set((*HYBRID, "matched")):
        raise ArithmeticError("Missing mix")
    p = {**a, **b}
    w, three = select("price", p)
    print("choice", p, w, flush=True)
    write("flock_grid", one + two + three)
    write("flock_choice", [dict(method=k, parameter=p[k], price=w[k]) for k in METHODS])


if __name__ == "__main__":
    main()
