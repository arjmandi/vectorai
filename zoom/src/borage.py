"""Same answer protocol as CHERVIL. Keep reader-specific observations and fits disjoint."""

from collections import defaultdict

import numpy as np

from .caraway import TEST, TRAIN, records
from .caraway_features import pages
from .caraway_scope import restore
from .chervil import FAMILIES, LONG, SHORT
from .chervil_field import METHODS, NULL
from .chervil_store import Entry
from .cumin import HOME
from .data import RESULTS
from .guten import check
from .tulip import digest


def public(key, stem="borage"):
    import csv

    with (RESULTS / (stem + "_" + key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def model_path(group, name, stem="borage"):
    return HOME / f"{stem}-{group}-{name}.txt"


def score_path(part, shard, stem="borage"):
    return HOME / f"{stem}-{part}-{shard}.npz"


def choice_path(part, stem="borage"):
    return HOME / f"{stem}-{part}-choices.npz"


def load_models(stem="borage"):
    import lightgbm as lgb

    models = {}
    for row in public("fit", stem):
        key = (row["family"], row["task"])
        f = model_path(*key, stem)
        check(key not in models and digest(f) == row["sha"])
        net = lgb.Booster(model_file=str(f), params={"verbosity": -1, "num_threads": 1})
        check(
            net.num_feature() == int(row["variables"])
            and net.current_iteration() == int(row["trees"])
        )
        models[key] = net
    check(set(models) == {(k, t) for k in FAMILIES for t in LONG + SHORT})
    return models


def requests(part, stem="borage"):
    check(part in ("val", "eval"))
    split = TEST if part == "eval" else TRAIN
    ledger = defaultdict(list)
    for r in public(part + "_scores", stem):
        ledger[r["shard"]].append(r)
    for row, scope in zip(records("source"), records("scope"), strict=True):
        if row["split"] != split:
            continue
        name = row["shard"]
        check(name == scope["shard"] and len(ledger[name]) == 1)
        f = score_path(part, name, stem)
        check(digest(f) == ledger[name][0]["sha"])
        with np.load(f) as z:
            data = dict(z)
        seq = restore(scope)
        i = 0
        for j, (s, kind, _) in enumerate(pages(row)):
            if kind != part:
                continue
            yield Entry.load(name, j, s, seq[j], data, i)
            i += 1
        check(i == len(data["rows"]) == int(ledger[name][0]["n"]))


def thresholds(stem="borage"):
    cuts = np.full((len(METHODS), 2), np.nan)
    for r in public("thresholds", stem):
        cuts[METHODS.index(r["name"]), ("long", "short").index(r["task"])] = float(r["score"])
    check(np.isfinite(cuts).all())
    return cuts


def from_file(part, stem="borage"):
    f = choice_path(part, stem)
    check(digest(f) == public(part + "_choices", stem)[0]["sha"])
    with np.load(f) as z:
        d = dict(z)
    check(tuple(d["methods"]) == METHODS and d["choices"].shape == d["scores"].shape)
    if part == "eval":
        check(
            np.array_equal(
                d["issued"], np.where(d["scores"] >= thresholds(stem), d["choices"], NULL)
            )
        )
    return d
