"""Compare exact path integrals with explicitly visited and count-compressed grids."""

import sys
from time import perf_counter as clock

import numpy as np

from src.rank_forecast import possible, signal
from src.rank_grid import batch, compressed, crossing_mass, loss_bound
from src.rank_motion import crossings, mask_for

from .common import write
from .contest_fit import read
from .hard_batch import groups
from .reopening import Calls, klist, ordered_gain

GRIDS = [1, 2, 4, 8, 16, 32, 64, 256, 1024, 4096, 65536, 2**20, 2**24, 2**32, 2**40, 2**48]


def scoring(c):
    a = c.a
    order, first = klist(c)
    known = np.zeros_like(order, dtype=bool)
    known[np.arange(c.n), order[:, 0]] = True
    x = possible(a, known, read())
    x.scores[known] = (a["prior"][known] + 1.5 * signal(first))[:, None]
    obs = ordered_gain(a["prior"], a["head"], c.raw[:, :, 3], 1.5, 0.0).astype("d")[:, :, None]
    return (
        order[:, 0],
        2.0 * a["head"][:, :, 2].astype("d"),
        dict(observed=(obs, np.ones_like(obs)), conditional=(x.scores, x.weights)),
    )


def audit(split):
    c = Calls(split)
    n = c.n
    opener, u, methods = scoring(c)
    blocks = groups(c.a, split)
    check = np.concatenate(blocks[:2])
    compressed(*[x[:1] for x in methods["conditional"]], u[:1], 4)
    crossings(*[x[:1] for x in methods["conditional"]], u[:1])
    grid = []
    ledger = []
    truth = None
    for kind, (y, p) in methods.items():
        t = clock()
        v, stats = crossings(y, p, u)
        exact = clock() - t
        ref = v[:, :, 1]
        if kind == "observed":
            truth = v
        t = clock()
        mass = np.vstack(
            [
                crossing_mass(y[b], p[b], u[b])
                for b in np.array_split(np.arange(n), max(1, n // 512))
            ]
        )
        setup = clock() - t
        for size in GRIDS:
            t = clock()
            sampled, counts = compressed(y, p, u, size)
            elapsed = clock() - t
            np.testing.assert_array_equal(stats[:, 1], counts[:, 1])
            err = np.abs(sampled - ref)
            width = mass / (2.0 * size)
            assert np.all(err <= width[:, :, None] + 2e-12)
            direct = directerr = np.nan
            if size <= 1024:
                t = clock()
                directv = batch(y[check], p[check], u[check], size)
                direct = clock() - t
                directerr = np.max(abs(directv - sampled[check]))
            grid.append(
                dict(
                    kind=kind,
                    grid=size,
                    n=n,
                    atoms=stats[:, 0].sum(),
                    changes=stats[:, 1].sum(),
                    runs=counts[:, 0].sum(),
                    ties=counts[:, 2].sum(),
                    peak_bits=counts[:, 3].max(),
                    seconds=elapsed,
                    integral=exact,
                    bound_setup=setup,
                    direct_n=len(check),
                    direct_s=direct,
                    direct_error=directerr,
                    mean=err.mean(),
                    worst=err.max(),
                    radius=width.mean(),
                    limit=width.max(),
                )
            )
            for k, cap in [(1, 2), (1, 3), (3, 4), (5, 6)]:
                q = sampled[:, :, k - 1]
                target = ref[:, :, k - 1]
                full = mask_for(target, opener, cap, blocks, k)
                picked = mask_for(q, opener, cap, blocks, k)
                bound = loss_bound(q, width, picked, opener, cap, blocks, k) / k
                diff = full.astype(int) - picked.astype(int)
                gap = (target * diff).sum(1) / k
                regret = np.array([gap[b].mean() for b in blocks])
                if np.any((regret < -1e-10) | (regret > bound + 1e-10)):
                    raise ArithmeticError("Unexpected coverage loss")
                actual = truth[:, :, 1, k - 1]
                ledger.append(
                    dict(
                        kind=kind,
                        grid=size,
                        k=k,
                        cap=cap,
                        n=n,
                        changed=(full != picked).any(1).sum(),
                        paid=(picked & ~full).sum(),
                        mean=gap.mean(),
                        worst=regret.max(),
                        bound=bound.mean(),
                        certified=(bound <= 1e-4).sum(),
                        identical=(bound <= 1e-12).sum(),
                        queues=len(blocks),
                        path=(picked * actual).sum() / (n * k),
                        base=(full * actual).sum() / (n * k),
                        original=(picked * truth[:, :, 0, k - 1]).sum() / (n * k),
                    )
                )
            print(
                split,
                kind,
                size,
                round(err.max(), 9),
                counts[:, 0].sum(),
                round(elapsed, 4),
                flush=True,
            )
            write("reopening_" + split + "_grid", grid)
            write("reopening_" + split + "_grid_decisions", ledger)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        assert split in ("check", "test", "adv")
        audit(split)
