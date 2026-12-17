"""Turn an immutable probability measure into protected, auditable displays."""

from itertools import product

import numpy as np
from scipy.special import softmax

from .azalea_model import KERNELS, MODES
from .azalea_path import couple, grid
from .azalea_scope import contains, spread
from .bind import earned
from .guten import WIDTHS, check
from .guten_windows import QUANTUM, fixed

ESTIMATES = {"prior": ("prior", "prior", 0.65, 0)}
for k, form, pow_id, blend in product(MODES, KERNELS, (65, 100), (0, 50)):
    ESTIMATES[f"{k}_{form}_{pow_id}_{blend}"] = (k, form, pow_id / 100, blend / 100)

SOLVERS = ("independent", "forward", "backward", "middle", "coupled")
MENUS = tuple(k + "__" + rule for k in ESTIMATES for rule in SOLVERS)
STOP = 128


def policy_names(chosen=None):
    if chosen is None:
        return MENUS
    check(chosen in MENUS and chosen.startswith("joint_") and chosen.endswith("__coupled"))
    return MENUS + ("sentences", "unprotected")


def atoms(d, i, name):
    method, k, p, m = ESTIMATES[name]

    def collect(mode, tag, power):
        prefix = mode + "_" + tag if mode != "prior" else mode
        probs = softmax(power * d[mode + "_location"][i])
        weights = (probs[:, None] * d[prefix + "_mass"][i]).ravel()
        return d[prefix + "_span"][i].reshape(-1, 2), weights

    a, x = collect(method, k, p)
    if m:
        b, y = collect("prior", "prior", 0.65)
        a = np.vstack([a, b])
        x = np.r_[x * (1 - m), y * m]
    check(abs(x.sum() - 1) < 1e-8 and (x >= 0).all())
    return a, fixed(x)


def closed(guard, intervals, mass, scope="guard"):
    a, b = intervals.T
    check(((a >= 0) & (a < b) & (b <= len(guard.cue))).all())
    if scope == "guard":
        a, b = guard.left[a], guard.right[b]
    elif scope == "sentences":
        a, b = guard.bounds[guard.sentence[a]], guard.bounds[guard.sentence[b - 1] + 1]
    elif scope != "unprotected":
        raise ValueError(scope)
    keep = (b - a <= WIDTHS[-1]) & (mass > 0)
    if not keep.any():
        return np.empty((0, 2), "i8"), np.empty(0, "i8")
    a, b, w = a[keep], b[keep], mass[keep]
    order = np.lexsort((b, a))
    spans = np.column_stack([a[order], b[order]])
    at = np.r_[0, 1 + np.flatnonzero(np.any(spans[1:] != spans[:-1], axis=1))]
    return spans[at], np.add.reduceat(w[order], at)


def expose(guard, d, i, name, scope="guard", limit=STOP):
    orig, mass = atoms(d, i, name)
    s, w = closed(guard, orig, mass, scope)
    g = grid(len(guard.cue), s, w)
    result = couple(g, limit=limit)
    offers = {}
    for k in SOLVERS:
        choice = result.choices[k]
        path = [spread(g.decode(mask)) for mask in choice.mask]
        for j, runs in enumerate(path):
            check(sum(b - a for a, b in runs) <= WIDTHS[j])
            check(k == "independent" or not j or contains(runs, path[j - 1]))
            if scope != "unprotected":
                check(all(guard.close(a, b, scope == "sentences") == (a, b) for a, b in runs))
            pay = earned(runs, orig, mass) if runs else 0
            check(pay == choice.gain[j] and 0 <= pay <= QUANTUM + len(mass))
        offers[k] = (path, choice.gain)
    opt = result.lower
    independent = result.choices["independent"].value
    greedy = max(result.choices[k].value for k in ("middle", "forward", "backward"))
    cert = (
        len(s),
        len(g.cells),
        result.expanded,
        result.calls,
        result.states,
        independent,
        greedy,
        opt,
        result.upper,
    )
    return offers, cert


def decode(shape, names):
    pieces, coords = shape["pieces"], shape["coords"]
    check(pieces.shape == (30, len(names), 3) and np.array_equal(names, shape["names"]))
    check(pieces.sum() == len(coords) and coords.shape == (len(coords), 2))
    stop = 0
    for i in range(len(pieces)):
        for t, k in enumerate(names):
            views = []
            for j in range(3):
                start = stop
                stop = start + int(pieces[i, t, j])
                runs = tuple(map(tuple, coords[start:stop].tolist()))
                check(spread(runs) == runs)
                views.append(runs)
            yield i, t, k, views
    check(stop == len(coords))


def build(guard, d, chosen=None):
    names = policy_names(chosen)
    requests = []
    coords = []
    gain = []
    sizes = []
    work = []
    pairs = [(k, "guard") for k in ESTIMATES]
    if chosen:
        pairs.extend((chosen.split("__")[0], kind) for kind in ("sentences", "unprotected"))
    for i in range(30):
        table = {}
        for name, scope in pairs:
            choices, cert = expose(guard, d, i, name, scope)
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
