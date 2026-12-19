"""Post hoc ceiling on support complements. No new retriever or selection rule."""

import sys

import numpy as np

from src.book_roots import OUT, check, emit, read, seals
from src.book_roots_direct import ADDED
from src.book_roots_grade import cuts
from src.book_roots_read import RAWDIRECT
from src.book_roots_report import group_by_title, weights
from src.book_roots_stages import connect


def compare(x, lim):
    keys = list(x["labels"])
    col = keys.index
    group = ("cosine", "weighted", "once")
    cheap = group + ADDED[:-1]
    direct = (*cheap, *RAWDIRECT)
    versions = {
        "packed": ("cosine",),
        "weighted": ("weighted",),
        "exact": ("analytic_limit",),
        "previous": group,
        "linear": ("cosine", "weighted", "raw_linear"),
        "non_iterative": cheap,
        "external": ("cross_large_local",),
        "retrieval": RAWDIRECT[1:6],
        "available": direct,
        "all_plus_exact": (*direct, "analytic_limit"),
    }
    out = []
    for part, mask in cuts(x).items():
        books, index, n, w = weights(x["book"][mask])
        required = x["required"][mask, None]
        for target, ok in (
            ("any3", x["hits"][mask, :, 1] > 0),
            ("all8", x["hits"][mask, :, 2] == required),
        ):
            known = ok[:, col("generated33")]
            if target == "any3":
                for id in ("legacy", "ideal_lower", "ideal_upper", "loose_lower", "loose_upper"):
                    check(np.array_equal(known, lim[id][mask]))
            for name, alts in versions.items():
                direct = ok[:, [col(a) for a in alts]].any(1)
                gained = known & ~direct
                lost = direct & ~known
                z = np.stack([gained, lost], axis=1)
                a = w @ group_by_title(z, index, n) * 100
                lo, hi = np.percentile(a[1:, 0], [2.5, 97.5])
                check(np.array_equal(direct | known, direct | gained))
                out.append(
                    dict(
                        part=part,
                        target=target,
                        menu=name,
                        n=len(known),
                        books=len(books),
                        readers=len(alts),
                        generated=known.sum(),
                        direct_union=direct.sum(),
                        both=(direct & known).sum(),
                        added=gained.sum(),
                        lost=lost.sum(),
                        max_union=(direct | known).sum(),
                        max_added_pp=a[0, 0],
                        lower=lo,
                        upper=hi,
                    )
                )
    return out


def run(act):
    seals("BOOK-ROOTS-PANELS", "BOOK-ROOTS-STAGES-PANELS", "BOOK-ROOTS-OVERLAP-CODE")
    x = connect(read(OUT / "book_roots_ranks.npz"), read(OUT / "book_roots_direct_panel.npz"))
    z = read(OUT / "book_roots_limits.npz")
    rows = compare(x, z)
    emit("overlap", rows, act)
    print(act, len(rows))


if __name__ == "__main__":
    run(*sys.argv[1:])
