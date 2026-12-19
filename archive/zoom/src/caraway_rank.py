"""Long candidate controls. Page labels are never inputs to these ranking functions."""

from functools import lru_cache

import numpy as np

from .caraway import BASE, records
from .guten import check
from .tulip import digest

SEED = 801936
FAMILY = ("lexical", "context", "transport")
SHALLOW = (
    "top",
    "bm25",
    "literal_bm25",
    "coverage",
    "rarity",
    "box_12",
    "concentration_12",
    "box_48",
    "concentration_48",
)
RR = ("bm25", "coverage", "concentration_12", "concentration_48", "lexical", "context")
FUSIONS = ("fusion", "all_fusion")
LEARNED = FAMILY + FUSIONS
TOP = tuple("primary_" + t for t in (SHALLOW[1:] + LEARNED))
NAMES = SHALLOW + LEARNED + TOP
FINAL = ("context", "transport", "primary_context", "primary_transport", "fusion", "all_fusion")
PRIOR = ("context", "primary_context", "fusion")
LIMIT = 16


def params():
    return dict(
        objective="binary",
        metric="None",
        min_data_in_leaf=40,
        lambda_l2=2.0,
        learning_rate=0.06,
        num_leaves=15,
        max_depth=5,
        max_bin=63,
        num_threads=1,
        seed=SEED,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )


def model_path(group, split):
    check(group in FAMILY and split in (-1, 0, 1, 2, 3))
    return BASE / f"{group}-fold-{split}.txt"


def order(v):
    check(v.ndim == 1 and np.isfinite(v).all())
    return np.argsort(-v, kind="stable")


def counts(v):
    idx = order(v)
    r = np.empty(len(idx), int)
    r[idx] = np.arange(1, len(idx) + 1)
    return r


def rankings(keys, x, pred):
    n = len(x)
    check(pred.shape == (n, len(FAMILY)) and np.isfinite(pred).all())
    top = x[:, keys.index("top")]
    check(((top == 0) | (top == 1)).all())
    scores = {t: x[:, keys.index(t)].astype(float) for t in SHALLOW}
    scores.update(zip(FAMILY, pred.T, strict=True))
    for k, methods in zip(FUSIONS, (RR, RR + ("transport",)), strict=True):
        scores[k] = np.sum([1 / (10 + counts(scores[t])) for t in methods], axis=0)
    out = [order(v) for v in scores.values()]
    # Stable partition preserves descending score and released order for equal scores.
    for p in out[1:]:
        out.append(np.r_[p[top[p] == 1], p[top[p] == 0]])
    check(tuple(scores) == SHALLOW + LEARNED and len(out) == len(NAMES))
    return np.array(out, dtype="i")


def shortlist(orders):
    """Use only the context fit and ordinary direct controls for a shared reader list."""
    columns = orders[[NAMES.index(key) for key in PRIOR]]
    return np.asarray(list(dict.fromkeys(columns.T.flatten()))[:LIMIT], "i")


def path(key):
    return BASE / (key + "-ranking.npz")


def observation(r):
    f = BASE / (r["shard"] + "-observations.npz")
    check(digest(f) == r["sha"])
    with np.load(f) as z:
        d = dict(z)
    check(
        d["ptr"][0] == 0
        and d["ptr"][-1] == int(r["candidates"]) == len(d["x"])
        and d["ptr"].shape == (int(r["pages"]) + 1,)
        and (np.diff(d["ptr"]) >= 0).all()
    )
    return d


@lru_cache(maxsize=1)
def model_table():
    return {(r["group"], int(r["fold"])): r["sha"] for r in records("fit")}


def machine(group, split):
    import lightgbm as lgb

    f = model_path(group, split)
    check(digest(f) == model_table()[group, split])
    return lgb.Booster(model_file=str(f), params={"num_threads": 1, "verbosity": -1})


def predict(d, fit):
    """All non-fitting rows use the full fit. Fitting rows use their omitted fold."""
    mask = np.where(fit, d["fold"], -1)
    selector = np.repeat(mask, np.diff(d["ptr"]))
    pred = np.empty((len(selector), len(FAMILY)))
    for k in sorted(set(mask)):
        take = selector == k
        for j, (name, cut) in enumerate(zip(FAMILY, d["cuts"], strict=True)):
            model = machine(name, int(k))
            check(model.num_feature() == cut)
            if np.any(take):
                pred[take, j] = model.predict(d["x"][take, :cut], num_threads=1)
    check(np.isfinite(pred).all() and (pred >= 0).all() and (pred <= 1).all())
    return pred


def locate(d, pred):
    keys = d["keys"].tolist()
    n = len(d["ptr"]) - 1
    positions = np.full((n, len(NAMES), LIMIT), -1, dtype="i")
    selected = np.full((n, LIMIT), -1, dtype="i")
    for j, (a, b) in enumerate(zip(d["ptr"][:-1], d["ptr"][1:], strict=True)):
        orders = rankings(keys, d["x"][a:b], pred[a:b])
        m = min(b - a, LIMIT)
        positions[j, :, :m] = orders[:, :m]
        selected[j, :m] = shortlist(orders)
    return dict(
        positions=positions, selected=selected, names=np.array(NAMES), ptr=d["ptr"], pred=pred
    )


def located(r):
    f = path(r["shard"])
    check(digest(f) == r["sha"])
    with np.load(f) as z:
        d = dict(z)
    check(tuple(d["names"]) == NAMES)
    return d
