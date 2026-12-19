"""The same 56 initial features as the dense reader, then paid local information."""

import json

from .guten import check
from .guten_features import feature_rows
from .pool import METHODS
from .sparse_model import LAYERS
from .sparse_model import TreeSet as Trees


def observations(data, mode, kind):
    check(mode in METHODS and kind in ("initial", "read"))
    return feature_rows(data, kind)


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
