"""Use the same budget solver and exact source-word protection for every comparison."""

from itertools import product

import numpy as np

from .azalea_display import SOLVERS, decode, expose
from .petal import check
from .tulip_forecast import STEPS

FIT = {
    f"{k}_{power}_{mix}": (k, power, mix) for k, power, mix in product(STEPS, (65, 100), (0, 50))
}
RAW = ("margin_half", "margin_one", "margin_best")
ESTIMATES = tuple(FIT) + RAW
MENUS = tuple(k + "__" + s for k in ESTIMATES for s in SOLVERS)


def policy_names(chosen=None):
    if chosen is None:
        return MENUS
    check(chosen in MENUS and "pulse" in chosen and chosen.endswith("__coupled"))
    return MENUS + ("sentences", "unprotected")


def assignments(d):
    # The existing direct solver applies a 0.65 factor to the auxiliary regional logit.
    # Undo that factor, preserving unit weight for the earlier frozen forecast.
    def args(k):
        return dict(
            direct_location=d[k + "_location"],
            direct_exact_mass=d[k + "_mass"],
            direct_exact_span=d[k + "_span"],
        )

    base = dict(
        prior_location=d["prior_location"] / 0.65,
        prior_mass=d["prior_mass"],
        prior_span=d["prior_span"],
    )
    table = {
        name: ({**args(k), **base}, f"direct_exact_{power}_{mix}")
        for name, (k, power, mix) in FIT.items()
    }
    plain = args("margin")
    z = plain["direct_location"]
    hard = np.full_like(z, -np.inf, dtype=float)
    hard[np.arange(len(z)), np.argmax(z, axis=1)] = 0
    check(np.isfinite(z).all())
    for name, value in zip(RAW, (0.5 * z, z, hard), strict=True):
        table[name] = (dict(plain, direct_location=value), "direct_exact_100_0")
    check(tuple(table) == ESTIMATES)
    return table


def build(guard, d, chosen=None):
    names = policy_names(chosen)
    table = assignments(d)
    tasks = [(k, "guard") for k in ESTIMATES]
    if chosen:
        tasks.extend((chosen.split("__")[0], kind) for kind in ("sentences", "unprotected"))
    shape = (30, len(names), 3)
    gain = np.empty(shape, "i8")
    pieces = np.empty(shape, "i2")
    coords = []
    proof = []
    expected = []
    for i in range(30):
        j = 0
        for key, scope in tasks:
            data, alias = table[key]
            options, cert = expose(guard, data, i, alias, scope)
            proof.append(cert)
            for tag in SOLVERS if scope == "guard" else ("coupled",):
                check(names[j] == (key + "__" + tag if scope == "guard" else scope))
                path, gain[i, j] = options[tag]
                for h, intervals in enumerate(path):
                    pieces[i, j, h] = len(intervals)
                    coords.extend(intervals)
                    expected.append(intervals)
                j += 1
        check(j == len(names))
    out = dict(
        names=np.asarray(names),
        pieces=pieces,
        coords=np.asarray(coords, "i").reshape(-1, 2),
        gain=gain,
        proof=np.array(proof, "i8").reshape(30, len(tasks), 9),
    )
    check(expected == [a for *_, path in decode(out, names) for a in path])
    return out
