"""Training examples for the quotation-granularity experiment. Fitting split only."""

import sys
import time

import numpy as np
import orjson
from rapidfuzz.distance import LCSseq

from src.overview import tokens
from src.quotation_offer import proposals
from src.subview import Pieces

from .common import write
from .edit_build import features, get
from .edit_data import FIT
from .ladder_data import ROOT
from .subview_build import AREA as PRIOR
from .subview_build import path as old

AREA = PRIOR / "sets"
SAMPLES = 64


def path(p, i):
    if p not in FIT:
        raise ValueError("Check calibration split")
    return AREA / f"sets-{p}-{i}.npz"


def sample(k, rng):
    if k == 0:
        return np.zeros(SAMPLES, dtype=np.int32)
    bit = 1 << np.arange(k)
    full = (1 << k) - 1
    selected = [*bit, *(2 * bit - 1), *(full - (bit - 1))]
    n = SAMPLES - len(selected)
    more = (rng.uniform(size=(n, k)) < rng.uniform(size=(n, 1))) @ bit
    return np.r_[selected, more].astype(np.int32)


def earn(offer, views, terms, ref, rng):
    n, k = offer.size.shape
    h = np.zeros((n, k), "i2")
    d = np.zeros((n, k, k), "i2")
    sets = np.empty((n, SAMPLES), "i4")
    score = np.empty((n, SAMPLES), "i2")
    grade = np.empty(n, float)
    for i, shown in enumerate(views):
        r = int(offer.count[i])
        x = [v for j in shown for v in terms[j]]
        widths = offer.size[i]
        parts = Pieces.from_terms(x, ref, widths)
        if LCSseq.similarity(x, ref) != parts.total:
            raise ArithmeticError("Whole view drift")
        h[i], d[i] = parts.h, parts.d
        grade[i] = 2 * parts.total / max(1, len(x) + len(ref))
        sets[i] = sample(r, rng)
        # One copy of each intermediate result within this offer.
        u, v = np.unique(sets[i], return_inverse=True)
        a = np.r_[0, widths.cumsum()]
        words = [x[a[j] : a[j + 1]] for j in range(r)]
        # Reconstruct independently from the displayed source boundaries.
        stops = np.r_[0, np.flatnonzero(np.diff(shown) > 1) + 1, len(shown)]
        if (len(shown) > 0 and r != len(stops) - 1) or any(
            [term for n in shown[stops[j] : stops[j + 1]] for term in terms[n]] != words[j]
            for j in range(r)
        ):
            raise ArithmeticError("Word boundary mismatch")
        rewards = [
            LCSseq.similarity([w for j, s in enumerate(words) if int(m) & (1 << j) for w in s], ref)
            for m in u.tolist()
        ]
        score[i] = np.asarray(rewards)[v]
        if r and (
            not np.array_equal(score[i, :r], h[i, :r])
            or not np.array_equal(score[i, r : 2 * r], parts.responses()[0, :r])
            or not np.array_equal(score[i, 2 * r : 3 * r], parts.responses()[:r, r - 1])
        ):
            raise ArithmeticError("Subset targets inconsistent with quantitative field")
    return dict(h=h, d=d, grade=grade, sets=sets, credit=score, target=np.full(n, len(ref), "i4"))


def run(smoke):
    AREA.mkdir(parents=True, exist_ok=True)
    stats = []
    begin = time.perf_counter()
    rng = np.random.default_rng(864793)
    for p in FIT:
        labels = orjson.loads((ROOT / f"train-{p}.json").read_bytes())
        for doc, obs in features(p):
            y = labels[doc.i]
            if doc.identifier != y["id"]:
                raise ArithmeticError("Incorrect paper ID")
            row = get(p, doc.i, True)
            index = {}
            terms = [[index.setdefault(t, len(index)) for t in s] for s in doc.terms]
            arrays = {}
            t = time.perf_counter()
            sites = [proposals(doc, obs, row, j) for j in range(3)]
            u = time.perf_counter()
            with np.load(old(p, doc.i)) as earlier:
                for j, site in enumerate(sites):
                    ref = [index.get(t, -1) for t in tokens(y["targets"][j])]
                    out = earn(site, row.views[j], terms, ref, rng)
                    if not np.array_equal(out["grade"], earlier[f"grade{j}"]):
                        raise ArithmeticError("A training response was changed")
                    for k, v in (site.arrays() | out).items():
                        arrays[f"{k}{j}"] = v
            end = time.perf_counter()
            filename = path(p, doc.i)
            if not smoke:
                np.savez(filename, **arrays)
            stats.append(
                dict(
                    part=p,
                    index=doc.i,
                    id=doc.identifier,
                    n=sum(len(v.count) for v in sites),
                    runs=sum(v.count.sum() for v in sites),
                    max_runs=max(v.count.max() for v in sites),
                    inputs=u - t,
                    labels=end - u,
                    bytes=0 if smoke else filename.stat().st_size,
                )
            )
            if doc.i % 120 == 0:
                print(p, doc.i, len(stats), round(time.perf_counter() - begin, 3), flush=True)
            if smoke and len(stats) == 12:
                print(stats[-1])
                return
    if len(stats) != 1263 or sum(v["n"] for v in stats) != 106131:
        raise ArithmeticError("Training cohort changed")
    write("quotation_build", stats)
    print(
        "prepared",
        len(stats),
        sum(v["bytes"] for v in stats),
        round(time.perf_counter() - begin, 3),
        flush=True,
    )


def packed():
    for p in FIT:
        for i in range(len(orjson.loads((ROOT / f"train-{p}.json").read_bytes()))):
            with np.load(path(p, i)) as f:
                for j in range(3):
                    yield p, i, j, {k[:-1]: f[k] for k in f.files if k.endswith(str(j))}


if __name__ == "__main__":
    run("smoke" in sys.argv)
