"""Observe underflow, check ordinary prices, and bound the whole lattice of displays."""

import gc
import resource
import sys
from time import perf_counter as clock

import numpy as np

from src.claim_log import log_increments, no_middle, price_knots
from src.clause_data import read
from src.native import extension
from src.sheet_controls import expected_sign

from .clause_calibrate import outfile
from .common import write
from .sheet_scale import examples


def measure(p, q, w, c, ids, kind, note):
    n, d = p.shape
    direct = extension("claim_mixture").prefix(p, q, w, ids)
    t = clock()
    z, lost = log_increments(p, q, w, ids)
    elapsed = clock() - t
    t = clock()
    proof = no_middle(p, w, c, lost)
    checked = clock() - t
    perm = c[ids]
    linear = np.diff(direct)
    old = price_knots(np.log(linear, where=linear > 0, out=np.full_like(linear, -np.inf)), perm)
    partial_order = np.argsort(np.log(perm) - z[2], kind="stable")
    total = proof.mass
    common = dict(
        n=n,
        questions=d,
        inputs=p.size,
        shape=kind,
        note=note,
        time=elapsed,
        proof_s=checked,
        old=np.count_nonzero(linear > 0),
        minimum=proof.worst,
        small=proof.small,
        bound=proof.high_bound,
        threshold=proof.threshold,
        proved=int(proof.proved),
        declared=total,
        prior_knots=len(old[0]),
    )
    rows = []
    for j, key in enumerate(("complete", "log", "partial", "partial_sorted")):
        data = z[min(2, j)]
        fee = perm
        if j == 3:
            data = data[partial_order]
            fee = perm[partial_order]
        t = clock()
        ends, rates = price_knots(data, fee)
        slopes = clock() - t
        masses = np.logaddexp.accumulate(data)
        drift = abs(np.exp(masses) - direct[1:]).max() if j == 0 else np.nan
        if drift > 1.0e-7 or (abs(np.exp(masses[-1]) - total) > 1.0e-7 and total > 0):
            raise ArithmeticError("Lost mass")
        if j == 0 and proof.proved and len(ends) != 1:
            raise ArithmeticError("Contradiction between pressure and supports")
        pos = (0.25, 0.5, 0.875)
        levels = [masses[max(0, int(n * f) - 1)] / np.log(10) for f in pos]
        rows.append(
            dict(
                **common,
                criterion=key,
                log_quarter=levels[0],
                log_half=levels[1],
                log_most=levels[2],
                log_first=masses[0] / np.log(10),
                available=np.isfinite(data).sum(),
                distinct=(np.diff(masses, prepend=-np.inf) > 0).sum(),
                represented=(np.exp(data) > 0).sum(),
                knots=len(rates),
                first=ends[0],
                seconds=slopes,
                same=int((j == 0) and np.array_equal(old[0], ends)),
                drift=drift,
                peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                * (1 if sys.platform == "darwin" else 1024),
            )
        )
    return rows


def stress():
    rows = []
    for n in (64, 512, 8192, 65536, 262144, 1048576):
        for d in (1, 17):
            for shape in ("rare", "dense"):
                p, q, w, idx = examples(n, d, shape)
                x = measure(p, q, w, np.ones(n, int), idx, shape, "scale")
                print(
                    n,
                    d,
                    shape,
                    x[0]["proved"],
                    x[0]["available"],
                    x[0]["knots"],
                    x[0]["log_half"],
                    flush=True,
                )
                rows.extend(x)
                write("sheet_extremes", rows)
                del p, q, idx
                gc.collect()
    extra = []
    for n in (128, 1024, 32768):
        p, q, w, idx = examples(n, 17, "dense")
        for demand in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
            # Vary initiations of runs. The transition probability following a mark
            # stays at least as large as the new initiation probability.
            scale = min(1.0, demand / (0.115 * n))
            extra.extend(measure(scale * p, q, w, np.ones(n, int), idx, "scaled", demand))
            if scale == 1.0:
                break
    write("sheet_density", extra)


def observed(phase):
    book = read(phase)
    g = np.random.default_rng(108)
    views = [g.permutation(r.stop - r.start) for r in book.rows]
    rows = []
    for reader in ("external", "lexical", "shared"):
        with np.load(outfile(reader, phase)) as f:
            a = dict(f)
        for i, r in enumerate(book.rows):
            w = expected_sign(a["guess"][i], a["mentioned"][i], a["positive"][i])
            rows.extend(measure(a["p"][r], a["q"][r], w, book.words[r], views[i], reader, i))
    write(f"sheet_extremes_{phase}", rows)


if __name__ == "__main__":
    extension("claim_mixture")
    extension("claim_log")
    for mode in sys.argv[1:]:
        if mode == "stress":
            stress()
        elif mode in ("dev", "test"):
            observed(mode)
        else:
            raise ValueError(mode)
