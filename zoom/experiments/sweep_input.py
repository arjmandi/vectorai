"""Export only rank cells and relative outcomes. No source text, identifiers or raw scores."""

from hashlib import sha256

import numpy as np

from src.beacon import require, strength
from src.beacon_panel import development
from src.chime_fit import positions
from src.data import OUT
from src.fusion import path
from src.sweep import FIELDS, GATE, PROFILES, F, Profile, charge, groups, masks, read
from src.tilt import weights
from src.tilt_grid import SCALE, grades
from src.velocity_store import check_seals
from src.verdict_grade import Answers

from .beacon_select import frozen
from .chime_fit import recover
from .common import write
from .tilt_select import model
from .value_read import models

SOURCE = OUT / "sweep-ranks.npz"


def build(x, book, raw, c, u, v, prob):
    order, p, w, z, future = path(getattr(x.est, c), x.est.field(c, u, v), prob, "time")
    cut = charge(w[:, 1:] * future / z[:, 1:])
    start = groups([x.risk(g, c, u, v) for g in GATE])
    score = strength(x.y, raw)
    best, front = masks(order, score, weights(x.est.order, u, v))
    indices = np.column_stack((2 * x.pointer, 2 * order + 1))
    value = grades(book)[np.arange(book.n)[:, None], indices, :4]
    # Remove the archive ordering separately in each family, reproducibly.
    blocks = np.column_stack((start, cut, value.reshape(book.n, -1), best, front)).astype("<i8")
    permutation = sorted(range(book.n), key=lambda j: sha256(blocks[j].tobytes()).digest())
    return Profile(
        *(np.ascontiguousarray(t[permutation]) for t in (start, cut, value, best, front))
    ).verify()


def main():
    check_seals(
        "SWEEP-PLAN",
        "SWEEP-INPUT-CODE",
        "TILT-SELECT-CODE",
        "BEACON-FIT",
        "CHIME-FIT",
        "VALUE_MODELS",
        "VALUE_SELECTION",
    )
    data = development("check")
    y, raw = data[:2]
    book = Answers.make(*data)
    require(SCALE == F and book.n == 3072, "Changed design archive")
    x = model(y, frozen(), recover(), models("8-4694"))
    probabilities = {
        c: x.view.chance(c, "direct", *positions(y), raw.reshape(-1, 7)).reshape(book.n, 8)
        for c in ("winner", "source")
    }
    profiles = [build(x, book, raw, c, u, v, probabilities[c]) for c, u, v in PROFILES]
    counts = book.flags.sum(0)
    np.savez_compressed(
        SOURCE, counts=counts, **{k: np.stack([getattr(t, k) for t in profiles]) for k in FIELDS}
    )
    recovered, d = read(SOURCE)
    require(d == counts.tolist(), "Wrong denominator")
    rows = []
    for (c, u, v), a, b in zip(PROFILES, profiles, recovered, strict=True):
        require(
            all(np.array_equal(getattr(a, k), getattr(b, k)) for k in FIELDS), "Changed records"
        )
        rows.append(dict(clock=c, u=u, v=v, **b.inventory()))
    write("sweep_inputs", rows)
    print(
        "verified",
        len(rows),
        sum(r["pairs"] for r in rows),
        "price pairs",
        d,
        SOURCE.stat().st_size,
    )


if __name__ == "__main__":
    main()
