"""Record sizing and training-data assembly. No test questions or labels."""

from dataclasses import dataclass

import numpy as np
from common import BOOK_CAPS, BOOKS, PERCENTS, TASKS
from hidden import trajectory_path
from novels import calibration, targets
from record import HEADER, Spec, grid, half, qsize, quantize, seal
from stories import TEST_BYTES


@dataclass
class Panel:
    name: str
    x: np.ndarray
    y: np.ndarray
    xv: np.ndarray
    yv: np.ndarray
    groups: int
    sites: int

    @property
    def p(self):
        return self.x.shape[-1]

    @property
    def d(self):
        return self.y.shape[-1]

    def spec(self, kind, bits, m=1, rank=0):
        return Spec(kind, bits, self.groups, self.d, self.p, m, self.sites, rank)


def novel(book):
    assert book in BOOKS
    return Panel(
        f"novel-{book}",
        calibration("train"),
        targets(book, "train"),
        calibration("val"),
        targets(book, "val"),
        12,
        12,
    )


def semantic(task, split):
    assert task in TASKS
    z = np.load(trajectory_path(task, split))[None]
    x = grid(z.shape[1], 24)
    return Panel(f"task-{task}-{split}", x, z, x, z, 1, z.shape[1])


def cap_for(task, rate):
    return (TEST_BYTES[task] * rate + 99) // 100


def caps(panel):
    if panel.groups == 12:
        return BOOK_CAPS
    task = int(panel.name.split("-")[1])
    return tuple(cap_for(task, r) for r in PERCENTS)


def neural_size(s):
    g, m, p, d, b = s.groups, s.m, s.p, s.d, s.bits
    cost = HEADER.size + qsize(g * m, p, b) + 2 * g * m
    if s.kind == "flow":
        return cost + qsize(g * m, m, b)
    if s.kind in ("sine", "tanh"):
        return cost + qsize(g * d, m, b) + 2 * g * d
    raise ValueError("Not a network")


def largest(panel, kind, bits, cap):
    m = panel.d if kind == "flow" else 1
    s = panel.spec(kind, bits, m)
    if neural_size(s) > cap:
        return None
    while neural_size(panel.spec(kind, bits, m + 1)) <= cap:
        m += 1
    return panel.spec(kind, bits, m)


def encode_network(s, params, cap):
    qa = quantize(params["a"], s.bits)[0]
    qb = quantize(params["b"], s.bits)[0]
    c = half(params["bias"])
    if s.kind == "flow":
        return seal(s, [qa, qb, c], cap)
    if s.kind == "kv":
        return seal(s, [qb, qa, c], cap)
    return seal(s, [qb, c, qa, half(params["out"])], cap)


def ridge(x, y, lam=1e-4):
    """Fitted affine map with a separate unpenalized intercept per head."""
    x0, y0 = x.mean(axis=0), y.mean(axis=0)
    z = x - x0
    gram = z.T @ z
    penalty = lam * (np.trace(gram) / len(gram) + 1e-8)
    w = np.linalg.solve(gram + np.eye(len(gram)) * penalty, z.T @ (y - y0))
    return w.T, y0 - x0 @ w
