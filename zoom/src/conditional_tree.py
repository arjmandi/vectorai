"""Specialize a shallow symmetric tree ensemble for many different observations per row."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .native import extension


class Ensemble:
    def __init__(self, tree, last=6):
        self.model = tree
        self.last = last
        self.width = len(tree.feature_names_)
        if (
            type(last) is not int
            or not 1 <= last < self.width
            or tree.get_scale_and_bias() != (1.0, 0.0)
        ):
            raise ValueError("Expected unscaled single-output trees")
        with TemporaryDirectory() as d:
            location = Path(d) / "tree.json"
            tree.save_model(str(location), format="json")
            data = json.loads(location.read_text())
        if "oblivious_trees" not in data:
            raise ValueError("Symmetric trees required")
        self.trees = count = len(data["oblivious_trees"])
        depth = max(len(row["splits"]) for row in data["oblivious_trees"])
        if not 1 <= depth <= 8:
            raise ValueError("Check tree depth")
        self.values = np.zeros((count, 1 << depth))
        off = self.width - last
        live = np.zeros(count, "i")
        mask = np.full(count, 255, "u1")
        keys = np.zeros((count, depth), "i")
        cuts = np.zeros((count, depth), "f")
        bits = np.zeros_like(keys)
        borders = tree.get_borders()
        raw = tree.get_leaf_values()
        step = 0
        for a, row in enumerate(data["oblivious_trees"]):
            size = 1 << len(row["splits"])
            if len(row["leaf_values"]) != size:
                raise ValueError("Invalid number of leaf values")
            self.values[a, :size] = raw[step : step + size]
            step += size
            for b, s in enumerate(row["splits"]):
                if s["split_type"] != "FloatFeature":
                    raise ValueError("Only numeric trees are supported")
                k = s["float_feature_index"]
                if data["features_info"]["float_features"][k]["flat_feature_index"] != k:
                    raise ValueError("Unexpected feature ordering")
                if k < off:
                    continue
                pos = live[a]
                keys[a, pos] = k - off
                cuts[a, pos] = s["border"]
                if not np.any(np.asarray(borders[k], "f") == cuts[a, pos]):
                    raise ValueError("Border mismatch")
                bits[a, pos] = 1 << b
                mask[a] &= 255 - (1 << b)
                live[a] += 1
        if step != len(raw) or not live.any():
            raise ValueError("Check leaf table and variable subset")
        self.take = idx = live > 0
        self.zero = mask[idx]
        self.shape = (self.values[idx], keys[idx], cuts[idx], bits[idx], live[idx])
        self.eval = extension("conditional_tree").evaluate

    def specialize(self, fixed):
        if (
            fixed.ndim != 2
            or fixed.shape[1] + self.last != self.width
            or not len(fixed)
            or not np.isfinite(fixed).all()
        ):
            raise ValueError("Invalid fixed inputs")
        x = np.empty((len(fixed), self.width), "f")
        x[:, : -self.last] = fixed
        x[:, -self.last :] = 0
        index = self.model.calc_leaf_indexes(x, thread_count=1)
        if index.shape != (len(fixed), self.trees) or index.max() >= self.values.shape[1]:
            raise ValueError("Invalid tree output")
        base = np.ascontiguousarray(index[:, self.take].astype("u1") & self.zero[None, :])
        closed = np.flatnonzero(~self.take)
        constant = self.values[closed[None, :], index[:, closed]].sum(1)
        shape = (len(fixed), self.last)

        def run(paid):
            if paid.ndim != 3 or paid.shape[1:] != shape or not np.isfinite(paid).all():
                raise ValueError("Check varying inputs")
            return self.eval(paid, base, constant, *self.shape)

        return run
