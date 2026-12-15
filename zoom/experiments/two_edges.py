"""Learn which partner a single root names. Transfer this rule to double comparisons."""

import sys
from time import perf_counter

import numpy as np

from src.two_edges import linked, template, transition_rows
from src.two_titles import Network
from src.twowiki import HOME

from .common import write
from .two_titles import tasks, train


def gather():
    start = perf_counter()
    x, y = [], []
    for q, key in tasks("fit"):
        names = {t for t, _ in key}
        if len(names) != 2:
            continue
        net = Network(q)
        root = [j for j, t in enumerate(net.names) if t in names and net.explicit[j]]
        if len(root) != 1:
            continue
        i = root[0]
        role, _ = linked(template(q.question, [net.names[i]]))
        if role is None:
            continue
        other = tuple(j for j in range(net.n) if j != i)
        features = transition_rows(net, i, role, other)
        x.append(features)
        y.append(np.array([net.names[j] in names for j in other], "u1"))
        if len(x) % 5000 == 0:
            print(len(x), features.shape, round(perf_counter() - start, 3), flush=True)
    np.savez_compressed(HOME / "transition.npz", x=np.vstack(x), y=np.concatenate(y))
    print("ready", len(x), round(perf_counter() - start, 3), flush=True)


def fit():
    with np.load(HOME / "transition.npz") as f:
        x, y = f["x"], f["y"]
    result = train(x, y, "transition", 390, 6, 0.13, 8149)
    write("twowiki_transition", [result])


if __name__ == "__main__":
    for job in sys.argv[1:]:
        {"gather": gather, "fit": fit}[job]()
