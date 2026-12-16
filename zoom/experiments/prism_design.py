"""Independent mesh and response resolution sweeps. Verify open-loop and live decisions."""

from time import perf_counter

import numpy as np

from src.beacon import require
from src.beacon_panel import build, development
from src.lantern import CELL, categories
from src.prism import (
    GRIDS,
    SIZES,
    combine,
    compare,
    conceal,
    execute,
    information_check,
    replay,
)
from src.prism_trial import DESIGN, STRESS, diagnostics, fixed, select, service, timed
from src.trail import solve
from src.trail_policy import laws
from src.velocity_store import check_seals

from .beacon_select import frozen
from .common import write
from .lantern_fit import recover


def reference(law, field, price, signals):
    return solve(law, field, [price], observations=CELL[2][signals].astype(np.uint8))


def main():
    check_seals(
        "BEACON-FIT",
        "LANTERN-FIT",
        "TRAIL-CORE-CODE",
        "PRISM-PLAN",
        "PRISM-CORE-CODE",
        "PRISM-DESIGN-CODE",
    )
    inputs = development("check")
    y, raw = inputs[:2]
    ledger = build(*inputs)
    require(ledger.n == 3072, "Wrong size")
    model = frozen()(y)
    channel = laws(model, recover(), y)
    price, field = fixed(model, "winner")
    signals = categories(y, raw)
    summaries, fine, live = [], [], []
    binary = reference(channel["winner", 2], field, price, signals)
    coarser = {}
    for h in SIZES:
        law = channel["winner", h]
        t0 = perf_counter()
        tested, bill = service(law, field, price, y, raw)
        sec = perf_counter() - t0
        compare(tested, execute(law, field, price, replay(conceal(signals, tested.mask))))
        require(np.array_equal(ledger.choose(tested.mask)["tokens"], bill), "Lost purchases")
        row = diagnostics(tested, price, True, sec, exact=binary if h == 2 else None)
        live.append(dict(symbols=h, **row))
        print("service", h, row["within"], row["gap"], row["seconds"], flush=True)
        for size, curved, levels in [(256, False, DESIGN), (256, True, DESIGN), (16, True, STRESS)]:
            sl = slice(size)
            address = law.cut(sl)
            f = select(field, sl)
            exact = reference(address, f, price, signals[sl]) if h == 2 else None
            runs = {}
            elapsed = {}
            for n in levels:
                runs[n], elapsed[n] = timed(address, f, price, signals[sl], n, curved)
                key = (n, curved)
                if h != 2:
                    information_check(coarser[key], runs[n])
                coarser[key] = runs[n]
            if curved and size == 256:
                compare(tested.cut(sl), combine([runs[n] for n in GRIDS], price))
            for n in levels:
                d = runs[n]
                row = diagnostics(d, price, curved, elapsed[n], runs[levels[-1]], exact)
                base = np.arange(size)
                summaries.append(
                    dict(
                        symbols=h,
                        curved=int(curved),
                        intervals=n,
                        baseline=levels[-1],
                        **row,
                        f1=ledger.f1[base, d.mask].mean(),
                        source=ledger.source[base, d.mask].mean(),
                    )
                )
                if size == 16:
                    for i in range(size):
                        fine.append(
                            dict(
                                symbols=h,
                                intervals=n,
                                row=i,
                                lower=d.lower[i],
                                upper=d.upper[i],
                                margin=d.margin[i],
                                first=int(d.first[i]),
                                reads=int(d.mask[i]).bit_count(),
                                mesh_work=int(d.actions[i]),
                                analytic=None if h != 2 else exact.value[0, i],
                            )
                        )
            print(
                h,
                size,
                curved,
                levels[-1],
                summaries[-1]["gap"],
                round(sum(elapsed.values()), 3),
                flush=True,
            )
    require(len(summaries) == 60 and len(fine) == 192 and len(live) == 3, "Missing study")
    write("prism_design", summaries)
    write("prism_fine", fine)
    write("prism_service", live)


if __name__ == "__main__":
    main()
