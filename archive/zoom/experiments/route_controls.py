"""Lock two non-neural-readout policies on the original selection panels."""

import itertools
import json
import sys
import time
from collections import Counter

import numpy as np

from src.data import OUT
from src.edit_features import OBSERVED
from src.overview import STOP, tokens
from src.route import at, lexical, solve, words
from src.subview import Pieces
from src.subview_offer import WIDTH

from .common import write
from .edit_build import features, get
from .edit_scores import predictions
from .edit_select import SETTINGS as OLD
from .edit_select import Proposal
from .ladder_data import VALID
from .ladder_views import LEVELS
from .scidata import load

SETTINGS = OUT / "route-controls.json"
TITLES = (1, 2, 4)
POWER = (-1, 0, 1)
RHO = (0.0, 0.5, 1.0)
PROFILE = list(itertools.product(TITLES, POWER))
LOCAL = list(itertools.product((*OBSERVED, "mean"), (0.0, 0.5), (0.0, 0.25)))
SPECS = {
    "lexical": [dict(title=t, exponent=e, rho=r) for r in RHO for t, e in PROFILE],
    "word": [dict(head=k, mix=a, adjacent=b) for k, a, b in LOCAL],
}


def units(view):
    return np.diff(np.r_[np.arange(0, len(view), WIDTH, dtype=int), len(view)])


def reference(doc, view, target):
    pieces = [doc.ids(view[i : i + WIDTH]) for i in range(0, len(view), WIDTH)]
    return Pieces.strings(pieces, target)


def dictionary(raw):
    return Counter(tokens(" ".join(raw["sentences"]))), set(tokens(raw["title"]))


def control(doc, obs, dictionary, j, view, choice=None):
    """The inexpensive controls see existing proposal data or source term frequencies."""
    groups = units(view)
    k = len(groups)
    loc = np.searchsorted(doc.group.positions, view)
    if k < 2 or not np.array_equal(doc.group.positions[loc], view):
        raise ValueError("Check source positions")
    frequency, title = dictionary
    index = {}
    count = []
    for z, i in enumerate(view):
        for t in doc.terms[i]:
            count.append((z // WIDTH, index.setdefault(t, len(index))))
    # One dummy column also covers offers containing only punctuation.
    hist = np.zeros((k, max(1, len(index))), dtype=int)
    if count:
        np.add.at(hist, tuple(np.asarray(count).T), 1)
    weights = np.zeros((len(PROFILE), hist.shape[1]))
    for i, (bonus, power) in enumerate(PROFILE):
        weights[i, : len(index)] = [
            (0.35 if t in STOP else 1.0)
            * (bonus if t in title else 1.0)
            * np.log(2 + frequency[t]) ** power
            for t in index
        ]
    if choice is None:
        lex = np.concatenate([lexical(hist, weights, r) for r in RHO])
    else:
        ri, p = divmod(choice["lexical"], len(PROFILE))
        lex = lexical(hist, weights[p : p + 1], RHO[ri])[0]
    pred = {n: obs.predictions[n][loc, j].astype(float) for n in OBSERVED}
    pred["mean"] = np.mean(list(pred.values()), axis=0)
    # The next word is part of the same quotation iff its address is adjacent.
    adjacent = np.r_[np.diff(view) == 1, False]
    grid = LOCAL if choice is None else [LOCAL[choice["word"]]]
    local = words(
        groups,
        np.stack([(1 - a) * pred[n][:, 0] + a * pred[n][:, 1] for n, a, b in grid]),
        np.stack([b * adjacent * pred[n][:, 2] for n, a, b in grid]),
    )
    return {"lexical": lex, "word": local if choice is None else local[0]}


def select(smoke):
    started = time.perf_counter()
    direct = json.loads(OLD.read_bytes())["direct"]
    scores = {m: np.zeros((3, len(x))) for m, x in SPECS.items()}
    eligible = np.zeros(3, dtype=int)
    n = 0
    for p in VALID:
        for (doc, obs), (ident, raw), record in zip(
            features(p), predictions(p), load(p), strict=True
        ):
            if ident != doc.identifier or ident != record["id"] or doc.target is None:
                raise ArithmeticError("Wrong validation identity")
            info = dictionary(record)
            row = get(p, doc.i, True)
            selected = Proposal.from_scores(row, raw).choose(direct)
            for j, view in enumerate(row.unpack(selected)):
                if len(view) <= WIDTH:
                    continue
                truth = reference(doc, view, doc.target[j])
                value = 2 * truth.responses() / max(1, truth.lengths.sum() + len(doc.target[j]))
                for method, est in control(doc, obs, info, j, view).items():
                    path = solve(est).starts
                    scores[method][j] += at(value, path)[:, :-1].mean(1)
                    if n < 3:
                        small = {k: i % len(v) for i, (k, v) in enumerate(SPECS.items())}
                        actual = control(doc, obs, info, j, view, small)[method]
                        if not np.allclose(est[small[method]], actual):
                            raise ArithmeticError("Inconsistent control")
                eligible[j] += 1
            n += 1
            if smoke and n == 4:
                print(n, eligible)
                return
        print(p, n, round(time.perf_counter() - started, 2), flush=True)
    if n != 384 or min(eligible) < 1:
        raise ArithmeticError("Incorrect selection set")
    stats = []
    spec = {}
    for j, key in enumerate(LEVELS):
        spec[key] = {}
        for m, v in scores.items():
            value = v[j] / eligible[j]
            best = int(value.argmax())
            spec[key][m] = best
            for i, score in enumerate(value):
                stats.append(
                    dict(
                        level=key,
                        method=m,
                        index=i,
                        eligible=eligible[j],
                        options=json.dumps(SPECS[m][i], sort_keys=True),
                        value=score,
                        chosen=int(i == best),
                    )
                )
            print(stats[best - len(value)], flush=True)
    write("route_selection", stats)
    body = json.dumps(spec, indent=2) + "\n"
    if SETTINGS.exists() and SETTINGS.read_text() != body:
        raise ArithmeticError("The selection changed")
    SETTINGS.write_text(body)


if __name__ == "__main__":
    select("smoke" in sys.argv)
