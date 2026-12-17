"""Compile an existing finite-threshold LightGBM ensemble without retraining."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .native import extension
from .sparse_model import LAYERS, TreeSet

ZERO = np.float32(1e-35)


def effective(value):
    """Fold LightGBM 4.7.0 dense-matrix input omission into each predicate."""
    if -ZERO <= value < 0:
        return np.nextafter(-ZERO, np.float32(-np.inf))
    if 0 <= value <= ZERO:
        return ZERO
    return value


def floor32(value):
    """Greatest representable single no greater than the finite double."""
    t = float(value)
    check(np.isfinite(t) and abs(t) <= float(np.finfo("f").max))
    x = np.float32(t)
    if float(x) > t:
        x = np.nextafter(x, np.float32(-np.inf))
    check(float(x) <= t)
    return x


@dataclass(frozen=True)
class Table:
    width: int
    features: np.ndarray
    cut: np.ndarray
    nodes: np.ndarray
    offsets: np.ndarray
    leaves: np.ndarray

    @property
    def size(self):
        return sum(
            a.nbytes for a in (self.features, self.cut, self.nodes, self.offsets, self.leaves)
        )

    def native(self):
        return extension("spruce").Forest(
            self.width,
            self.features,
            np.array([effective(t) for t in self.cut], "f"),
            self.nodes,
            self.offsets,
            self.leaves,
        )

    def edges(self):
        """One below, at and one above every predicate, plus signed zeros."""
        n = len(self.cut)
        a = np.zeros((3 * n + 2, self.width), "f")
        for j, y in enumerate(
            (
                np.nextafter(self.cut, np.float32(-np.inf)),
                self.cut,
                np.nextafter(self.cut, np.float32(np.inf)),
            )
        ):
            a[np.arange(n) + j * n, self.features] = y
        a[-1] = -0.0
        b = np.array(
            [
                np.nextafter(-ZERO, np.float32(-np.inf)),
                -ZERO,
                np.nextafter(-ZERO, np.float32(0)),
                np.nextafter(ZERO, np.float32(0)),
                ZERO,
                np.nextafter(ZERO, np.float32(np.inf)),
            ],
            "f",
        )
        return np.vstack([a[np.isfinite(a).all(1)], np.tile(b[:, None], (1, self.width))])


def compile_forest(spec):
    check(spec["num_tree_per_iteration"] == 1 and not spec["average_output"])
    width = spec["max_feature_idx"] + 1
    tests = {}
    nodes = []
    starts = [0]
    scores = []

    def visit(entry, leaves):
        if "leaf_value" in entry:
            check(not entry.get("leaf_coeff") and "split_feature" not in entry)
            leaves.append(float(entry["leaf_value"]))
            return -len(leaves)
        check(entry["decision_type"] == "<=" and entry["missing_type"] in ("None", "NaN"))
        key = (int(entry["split_feature"]), floor32(entry["threshold"]))
        idx = tests.setdefault(key, len(tests))
        left = visit(entry["left_child"], leaves)
        right = visit(entry["right_child"], leaves)
        nodes.append((idx, left, right))
        return len(nodes) - 1 - starts[-1]

    for j, item in enumerate(spec["tree_info"]):
        check(item["tree_index"] == j and item["num_cat"] == 0 and 1 <= item["num_leaves"] <= 64)
        leaves = []
        visit(item["tree_structure"], leaves)
        check(len(leaves) == item["num_leaves"] == len(nodes) - starts[-1] + 1)
        scores.extend(leaves)
        starts.append(len(nodes))
    columns = np.array([k[0] for k in tests], "i4")
    cut = np.array([k[1] for k in tests], "f")
    return Table(
        width,
        columns,
        cut,
        np.array(nodes, "i4").reshape(-1, 3),
        np.array(starts, "i4"),
        np.array(scores, "d"),
    )


class Compiled(TreeSet):
    def __init__(self, models):
        self.mode = models.mode
        check(tuple(models.entries) == LAYERS)
        self.tables = {}
        self.entries = {}
        for key, (names, v) in models.entries.items():
            t = compile_forest(v.dump_model())
            check(len(names) == t.width)
            self.tables[key] = t
            self.entries[key] = (names, t.native())

    def predict(self, s, t, names, x):
        keys, forest = self.entries[s, t]
        check(tuple(names) == keys and x.shape[-1] == len(names) and x.dtype == np.float32)
        a = np.ascontiguousarray(x.reshape(-1, len(keys)))
        z = forest.predict(a)
        check(np.isfinite(z).all() and len(z) == len(a))
        return z.reshape(x.shape[:-1])

    def audit(self, reference):
        records = []
        for key, table in self.tables.items():
            x = table.edges()
            names = self.entries[key][0]
            a = self.predict(*key, names, x)
            b = reference.predict(*key, names, x)
            check(np.array_equal(a, b))
            records.append(
                dict(
                    kind=key[0],
                    target=key[1],
                    columns=table.width,
                    rows=len(x),
                    nodes=len(table.nodes),
                    tests=len(table.cut),
                    trees=len(table.offsets) - 1,
                    bytes=table.size,
                )
            )
        return records
