"""Preserve the sparse reader's observations and add only available static scores."""

import json

import numpy as np

from .guten import check
from .guten_features import Features
from .radial_rank import KEYS, METHODS
from .sparse_model import LAYERS
from .sparse_model import TreeSet as Trees
from .sparse_model import observations as base


def observations(data, mode, kind):
    check(mode in METHODS)
    orig = base(data, "bag" if mode == "plain" else "pair", kind)
    extra = [k for k in KEYS[mode] if k != "field"]
    added = {}
    for domain, keys in (("wide", ("static", "local", *extra)), ("local", ("local", *extra))):
        for k in keys:
            name = domain + "_" + k
            a = data[name]
            added[name] = a
            added["gap_" + name] = a[:, :1] - a
            added[name + "_rank"] = data[name + "_rank"]
    names = (*orig.names, *added)
    x = np.concatenate((orig.x, np.stack(list(added.values()), axis=-1)), axis=-1, dtype="f")
    check(
        x.shape == (*orig.x.shape[:2], len(names))
        and np.isfinite(x).all()
        and len(set(names)) == len(names)
    )
    return Features(names, x, orig.anchor, orig.edges, orig.parent, orig.width)


class TreeSet(Trees):
    def __init__(self, path, mode):
        import lightgbm as lgb

        record = json.loads(path.read_bytes())
        check(record["mode"] == mode and mode in METHODS)
        data = record["weights"]
        self.mode = mode
        self.entries = {}
        for s, t in LAYERS:
            item = data[s + "." + t]
            self.entries[s, t] = (tuple(item["inputs"]), lgb.Booster(model_str=item["model"]))
        check(len(data) == len(LAYERS))
