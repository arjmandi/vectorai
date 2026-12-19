"""Transfer the frozen location and neural readers to unseen source records."""

from itertools import islice

import numpy as np

from .caraway_features import features
from .caraway_rank import LIMIT, NAMES, locate, predict
from .caraway_reader import BOUNDARY
from .caraway_scope import boundaries
from .chervil import Page
from .ginger import HOME, N, Source, load_np, public, rows
from .guten import check

OBS = HOME / "locations.npz"
MODES = ("original", "trained")


def candidates(sources):
    keys = None
    vals = []
    points = []
    end = []
    for src in sources:
        names, cuts, x, where, _ = features(src.ids)
        if keys is None:
            keys = names, cuts
        check(keys == (names, cuts))
        vals.append(x)
        points.append(where)
        end.append(boundaries(src.ids["tokens"], np.arange(src.n)))
    return dict(
        ptr=np.cumsum([0, *map(len, vals)], dtype="i"),
        x=np.concatenate(vals),
        point=np.concatenate(points),
        keys=np.array(keys[0]),
        cuts=np.asarray(keys[1], "i"),
        fold=np.zeros(len(end), "i"),
        bits=np.concatenate(end),
        page_ptr=np.cumsum([0, *map(len, end)], dtype="i"),
    )


def positions(d):
    forecasts = predict(d, np.zeros(len(d["fold"]), bool))
    r = locate(d, forecasts)
    return {**d, **r}


def geometry():
    x = load_np(OBS, public("locations")[0]["sha"])
    check(
        tuple(x["names"]) == NAMES
        and len(x["ptr"]) == N + 1
        and x["selected"].shape == (N, LIMIT)
        and x["page_ptr"][-1] == len(x["bits"])
    )
    return x


def pieces():
    stream = rows()
    for block, start in enumerate(range(0, N, BOUNDARY)):
        buf = [Source.make(s) for s in islice(stream, BOUNDARY)]
        check(len(buf) == min(N - start, BOUNDARY))
        yield block, start, buf
    check(next(stream, None) is None)


def path(mode, block):
    check(mode in MODES and 0 <= block < (N + BOUNDARY - 1) // BOUNDARY)
    return HOME / (mode + f"-read-{block:03d}.npz")


def observations(mode):
    d = geometry()
    records = public(mode + "_reads")
    for (block, offset, buf), r in zip(pieces(), records, strict=True):
        check((int(r["block"]), int(r["start"]), int(r["pages"])) == (block, offset, len(buf)))
        x = load_np(path(mode, block), r["sha"])
        for j, s in enumerate(buf, offset):
            a, b = d["page_ptr"][j : j + 2]
            yield Page.make("english", j, s.ids, d["bits"][a:b], d, d, x)
