"""A common bounded path search for all direct and differential readers."""

from itertools import product

import numpy as np

from .azalea_display import SOLVERS, decode, expose
from .azalea_model import KERNELS
from .guten import check
from .magnolia_words import METHODS

RAW = ("raw_one", "raw_eight", "raw_best")
ESTIMATES = (
    tuple(
        f"{k}_{form}_{p}_{mix}" for k, form, p, mix in product(METHODS, KERNELS, (65, 100), (0, 50))
    )
    + RAW
)
MENUS = tuple(k + "__" + rule for k in ESTIMATES for rule in SOLVERS)


def policy_names(chosen=None):
    if chosen is None:
        return MENUS
    check(chosen in MENUS and chosen.startswith("integral_") and chosen.endswith("__coupled"))
    return MENUS + ("sentences", "unprotected")


def assignments(d):
    # Reuse the direct optimizer on different measures without varying one search setting.
    def substitute(prefix):
        return {
            "direct_" + k.removeprefix(prefix + "_"): z
            for k, z in d.items()
            if k.startswith(prefix + "_")
        }

    prior = {k: v for k, v in d.items() if k.startswith("prior_")}
    sets = {k: {**prior, **substitute(k)} for k in METHODS}
    table = {}
    for name in ESTIMATES[: -len(RAW)]:
        k, tail = name.split("_", 1)
        table[name] = (sets[k], "direct_" + tail)
    raw = substitute("raw")
    z = raw["direct_location"]
    hard = np.full_like(z, -np.inf, dtype=float)
    hard[np.arange(len(z)), np.argmax(z, axis=1)] = 0
    check(np.isfinite(z).all())
    for name, signal in zip(RAW, (z, z * 8, hard), strict=True):
        table[name] = (dict(raw, direct_location=signal), "direct_exact_100_0")
    check(tuple(table) == ESTIMATES)
    return table


def build(guard, d, chosen=None):
    names = policy_names(chosen)
    requests = []
    coords = []
    gain = []
    sizes = []
    work = []
    assigned = assignments(d)
    pairs = [(k, "guard") for k in ESTIMATES]
    if chosen:
        pairs.extend((chosen.split("__")[0], kind) for kind in ("sentences", "unprotected"))
    for i in range(30):
        table = {}
        for name, scope in pairs:
            config, alias = assigned[name]
            choices, cert = expose(guard, config, i, alias, scope)
            work.append(cert)
            if scope == "guard":
                for tag, (views, scores) in choices.items():
                    table[name + "__" + tag] = views, scores
            else:
                table[scope] = choices["coupled"]
        check(tuple(table) == names)
        for k in names:
            views, score = table[k]
            gain.append(score)
            requests.extend(views)
            for view in views:
                coords.extend(view)
                sizes.append(len(view))
    ans = dict(
        names=np.asarray(names),
        pieces=np.asarray(sizes, "i2").reshape(30, len(names), 3),
        coords=np.asarray(coords, "i").reshape(-1, 2),
        gain=np.asarray(gain, "i8").reshape(30, len(names), 3),
        proof=np.asarray(work, "i8").reshape(30, len(pairs), -1),
    )
    seen = [v for *_, views in decode(ans, names) for v in views]
    check(seen == requests)
    return ans
