"""Verify the frozen decomposition at the historical support measures."""

import sys

import numpy as np

from src.book_roots import BOOKS, OUT, check, dest, emit, encoded, read, rows, save, seals, sha
from src.book_roots_grade import LEVELS, ranks
from src.book_roots_read import display
from src.book_roots_stages import describe, tie_effect
from src.novel_control_data import CAPS
from src.novel_control_grade import combine, grade

from .book_roots_direct import CODE, STAGE, TIE
from .novel_control_grade import tags

FILES = ("BOOK-ROOTS-STAGES-CODE", "BOOK-ROOTS-DIRECT-READY", "BOOK-ROOTS-PANELS")
PANELS = ("direct_panel", "tie_panel")


def changed(left, right, n, m, levels):
    """Count queries receiving a different set, ignoring the order of the same words."""

    def stage(packed):
        v = np.full(n * m, levels + 1, "B")
        v[packed >> 3] = packed & 7
        return v.reshape(n, m)

    a, b = stage(left), stage(right)
    return [((a <= i) != (b <= i)).any(axis=1).sum() for i in range(1, levels + 1)]


def assess(load, target, words):
    a, b = (load(STAGE + "_" + x, TIE) for x in ("keep", "change"))
    check(np.array_equal(a["labels"], b["labels"]))
    out = dict(book=np.full(len(target.groups), TIE, "i"), required=target.required)
    for k in ("ranks", *CAPS):
        if k == "ranks":
            pair = [ranks(target, z, words) for z in [a, b]]
            changes = np.array(
                [
                    np.any(
                        np.sort(a["orders"][:, :, :cap], axis=2)
                        != np.sort(b["orders"][:, :, :cap], axis=2),
                        axis=2,
                    ).sum(1)
                    for cap in LEVELS
                ]
            ).T
        else:
            va, vb = display(a, k), display(b, k)
            pair = [grade(target, d, words) for d in [va, vb]]
            changes = np.array(
                [
                    changed(x, y, len(target.groups), len(words), len(CAPS[k]))
                    for x, y in zip(va.choices, vb.choices, strict=True)
                ]
            )
        out[k + "_labels"] = a["labels"]
        out[k + "_changed"] = changes
        for key in ("used", "hits"):
            out[k + "_" + key] = np.stack([t[key] for t in pair])
    return out


def panels(mode):
    seals(*CODE, *FILES)
    pins = {(r["kind"], int(r["book"])): r["digest"] for r in rows("book_roots_direct_files")}
    check(len(pins) == len(BOOKS) + 2)

    def load(kind, b):
        p = dest(kind, b)
        check(sha(p) == pins[kind, b])
        return read(p)

    out = {}
    for b in BOOKS if mode == "export" else reversed(BOOKS):
        price = encoded(b, ("graph",))["graph"]["words"]
        target = tags(b, len(price))
        out[b] = ranks(target, load(STAGE, b), price)
        if b == TIE:
            second = assess(load, target, price)
    first = combine([out[b] for b in BOOKS])
    for key, panel in zip(PANELS, (first, second), strict=True):
        save(OUT / f"book_roots_{key}.npz", panel, mode)
        print(mode, key, len(panel["book"]))


def report(mode):
    check(mode in ("export", "verify", "replay"))
    seals(*FILES, "BOOK-ROOTS-STAGES-PANELS")
    if mode != "export":
        seals("BOOK-ROOTS-STAGES-RESULTS")
    a, b = [read(OUT / f"book_roots_{key}.npz") for key in PANELS]
    tally, paths = describe(read(OUT / "book_roots_ranks.npz"), a)
    for k, t in (("transforms", tally), ("steps", paths), ("tie_effects", tie_effect(b))):
        emit(k, t, mode)
        print(k, mode, len(t))


if __name__ == "__main__":
    task, mode = sys.argv[1:]
    {"panels": panels, "report": report}[task](mode)
