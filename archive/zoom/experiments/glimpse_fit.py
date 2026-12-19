"""One immutable set of fits, no label from a validation or test title."""

from time import perf_counter as clock

import numpy as np

from src.data import OUT
from src.glimpse_model import PENALTIES, Panel, design, model, name, optimize
from src.glimpse_read import CAPS, FAMILIES, WIDTH, stats
from src.portrait import ensure
from src.velocity_store import check_seals

from .common import write
from .glimpse_build import collection, reopen
from .story_data import targets

FILE = OUT / "glimpse-fits.npz"


def sample(split, bid, n):
    sources = targets(split, bid)["chapters"]
    ensure(n == len(sources) and all(v for v in sources))
    return [s for q in sources for s in q], np.repeat(np.arange(n), [len(q) for q in sources])


def features():
    report = []
    xs = []
    ys = []
    dims = []
    t0 = clock()
    for i, row in enumerate(collection("train")):
        start = clock()
        book = reopen(row)
        bid = row["book"]
        prompts, y = sample("train", bid, book.n)
        a = clock()
        data, x, bill = stats(book, prompts)
        b = clock()
        report.append(
            dict(
                book=bid,
                n=book.n,
                requests=len(y),
                words=data.sizes[:, -1].sum(),
                keys=bill[:, -1, 0].sum(),
                steps=bill[:, -1, 2].sum(),
                open=a - start,
                read=b - a,
            )
        )
        xs.append(x)
        ys.append(y)
        dims.append(book.n)
        if i % 16 == 15:
            print("observed", i + 1, round(b - t0, 3), flush=True)
    panel = Panel.from_groups(ys, dims)
    ensure(len(panel.begin) == 7623 and len(panel.owner) == 280229)
    write("glimpse_prep", report)
    return xs, panel


def fit():
    check_seals(
        "GLIMPSE-PLAN",
        "GLIMPSE-WRITE",
        "GLIMPSE-READER",
        "GLIMPSE-BUILD",
        "GLIMPSE-FIT-PLAN",
        "GLIMPSE-FIT",
    )
    models = {}
    report = []
    xs, panel = features()
    start = clock()
    for slot, cap in enumerate(CAPS):
        y = np.concatenate([x[:, slot].reshape(-1, WIDTH) for x in xs])
        for family in FAMILIES:
            t = clock()
            x, s = design(panel, y, family)
            ready = clock()
            prior = None
            for j in reversed(range(len(PENALTIES))):
                penalty = PENALTIES[j]
                a = clock()
                w, row = optimize(panel, x, penalty, prior)
                b = clock()
                prior = w
                tag = name(family, j)
                models.setdefault(tag, []).append(model(w, s))
                report.append(
                    dict(
                        method=tag,
                        cap=cap,
                        penalty=penalty,
                        features=x.shape[1],
                        prep=(ready - t if j == len(PENALTIES) - 1 else 0.0),
                        seconds=b - a,
                        **row,
                    )
                )
                print(
                    tag,
                    cap,
                    row["iterations"],
                    round(row["loss"], 6),
                    round(row["gradient"], 7),
                    round(b - start, 2),
                    flush=True,
                )
            del x
        del y
    np.savez(FILE, **{k: np.stack(v) for k, v in models.items()})
    write("glimpse_fit", report)
    print(
        "verified",
        len(models),
        len(report),
        sum(x["converged"] for x in report),
        FILE.stat().st_size,
        round(clock() - start, 2),
        flush=True,
    )


if __name__ == "__main__":
    fit()
