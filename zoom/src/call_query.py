"""Choose costly query encodings before observing any contextual score or evidence."""

from dataclasses import dataclass

import numpy as np

from .library_route import quantity


def features(questions, p, count, size):
    words = quantity(questions)
    n = len(p)
    if (
        p.ndim != 2
        or len(questions) != n
        or count.shape != (n, 4)
        or p.shape[1] != len(size)
        or p.shape[1] < 4
        or (p < 0).any()
        or (count < 0).any()
    ):
        raise ValueError("Check book and count forecasts")
    index = np.argsort(-p, axis=1, kind="stable")
    prob = np.take_along_axis(p, index, 1)
    entropy = -(p * np.log(np.maximum(1e-80, p))).sum(1)
    support = count @ np.arange(1.0, 5.0)
    breadth = 1 + (prob.cumsum(1) < 0.9).sum(1)
    lens = np.log(np.maximum(1, size[index]))
    values = np.column_stack(
        [
            words[:, 1],
            entropy,
            support,
            prob[:, :4],
            prob[:, 0] - prob[:, 1],
            (p * p).sum(1),
            breadth,
            lens[:, 0],
            np.sum(lens * prob, axis=1),
            count,
            words[:, 2:],
        ]
    )
    if (
        not np.isfinite(values).all()
        or not np.allclose(p.sum(1), 1)
        or not np.allclose(count.sum(1), 1)
    ):
        raise ValueError("Nonfinite query features or invalid probabilities")
    return values


def allocate(value, rate):
    a = np.asarray(value)
    if a.ndim != 1 or not a.size or not 0 <= rate <= 1 or not np.isfinite(a).all():
        raise ValueError("Invalid budget")
    need = int(np.floor(rate * len(a) + 0.5))
    order = np.argsort(-a, kind="stable")
    use = np.zeros(len(a), bool)
    use[order[:need]] = True
    return use


def replay(value, rate, batch=128):
    if type(batch) is not int or batch <= 0:
        raise ValueError("Invalid batch")
    return np.concatenate(
        [allocate(value[k : k + batch], rate) for k in range(0, len(value), batch)]
    )


@dataclass
class Call:
    mu: np.ndarray
    scale: np.ndarray
    linear: np.ndarray
    tree: object

    def score(self, x, method):
        if method == "tree":
            return self.tree.predict(x, thread_count=1)
        if method == "constant":
            return np.zeros(len(x))
        if method == "linear":
            return ((x - self.mu) / self.scale) @ self.linear
        if method in ("length", "entropy", "support"):
            return x[:, {"length": 0, "entropy": 1, "support": 2}[method]]
        if method.startswith("low_"):
            return -self.score(x, method[4:])
        raise ValueError(method)
