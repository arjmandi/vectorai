"""A small decision table for each actual retriever candidate, without a marked rival."""

import numpy as np

from .data import CACHE
from .guten import check
from .native import extension
from .sumac import MODES
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals

HOME = CACHE / "mango"
DECODERS = (
    "maple",
    "sumac",
    "product",
    "best_maple",
    "best_sumac",
    "best_product",
    "average",
    "robust",
    "regret",
    "locator",
)
FIELDS = ("left", "right", "p_maple", "p_sumac", "p_product", "u_maple", "u_sumac", "u_product")
SPLITS = ("pilot", "tune", "check")


def file(stage):
    check(stage in SPLITS)
    return HOME / (stage + "-forecasts.npz")


def ranges(ptr, ix):
    n = np.diff(ptr)[ix]
    index = ptr[ix] - np.r_[0, np.cumsum(n[:-1])]
    return np.repeat(index, n) + np.arange(n.sum())


def compare(a, b, ptr, locator):
    result = extension("mango").decode(a, b, ptr, locator)
    n = len(ptr) - 1
    check(result.shape == (n, len(DECODERS), len(FIELDS)) and np.isfinite(result).all())
    start, end = result[:, :-1, 0], result[:, :-1, 1]
    check((start >= 0).all() and (end > start).all() and (end <= np.diff(ptr)[:, None]).all())
    check((end - start <= 30).all() and np.array_equal(result[:, -1, :2], locator))
    check((result[:, :, 2:] >= 0).all() and (result[:, :, 2:] <= 1).all())
    for i in range(3):
        for j, k in ((2 + i, i), (5 + i, i + 3)):
            check((result[:, k, j] + 1e-10 >= result[:, :-1, j].max(1)).all())
    return result


def reopen(stage):
    check_seals("MANGO-" + stage.upper() + "-VIEWS")
    rows = table("mango_" + stage + "_forecasts")
    check(set(r["sha"] for r in rows) == {digest(file(stage))})
    with np.load(file(stage)) as z:
        d = dict(z)
    check(
        tuple(d["decoders"]) == DECODERS
        and tuple(d["fields"]) == FIELDS
        and tuple(d["modes"]) == MODES
    )
    check(d["ids"].shape == (int(rows[0]["questions"]), 8))
    check(d["scores"].shape == (len(MODES), *d["ids"].shape))
    check(d["choices"].shape == (*d["scores"].shape, len(DECODERS), len(FIELDS)))
    check((d["choices"][:, :, :, 9, :2] == d["locator"][None, :, :, :2]).all())
    return d
