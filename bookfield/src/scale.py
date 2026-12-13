"""Exploratory field with an explicit scale coordinate and a nested extractive reading."""

import numpy as np
from tokenizers import Tokenizer

from .field import ROOT, basis, generate, load, solve_grid
from .tokenflow import cases, index
from .values import invert

OUT = ROOT / "output"


def envelope(levels, intervals, shift=0.0):
    """Samples h_l(t) at left endpoints on the unit interval (unless shifted)."""
    if intervals < 1:
        raise ValueError("positive interval count required")
    t = (np.arange(intervals) + shift) / intervals
    ell = np.asarray(levels, dtype=int)[:, None]
    return np.where(ell == 0, 1.0, 1 - np.cos(2 * np.pi * 2.0 ** (ell - 1) * t[None, :]))


def elapsed(levels, intervals, shift=0.0):
    return envelope(levels, intervals, shift).mean(1)


def scaled_table(intervals, r=33, max_level=6, shift=0.0):
    """Solve the separable time-gated flow by a change of time, reusing 16 field shapes."""
    times = elapsed(np.arange(max_level + 1), intervals, shift)
    grid = generate(load(), cases(1)) @ basis(r)
    # A time of one corresponds to 16 Euler steps. At fixed phase there is no aliasing
    # other than the designed on/off gate. A shifted phase may multiply time by two.
    values = np.stack([solve_grid(grid, int(np.rint(16 * t))) for t in times])
    return values, times


def ordered_symbols(book, levels, intervals, r=33):
    """Compute active signs from solutions. Zero states are unread. No slot in this branch holds source IDs."""
    with np.load(OUT / f"{book}-lexical.npz") as data:
        raw = data["bits"]
        offsets = data["offsets"].astype(int)
    flags = np.unpackbits(raw.view("u1"), bitorder="little").reshape(-1, 64)
    address = index(flags, 1)
    masses, t = scaled_table(intervals, r, int(levels.max()))
    band = np.repeat(levels, np.diff(offsets))
    solved = masses[band[:, None], address]
    active = (np.abs(solved) > 0.1).all(1)
    assert np.array_equal(active, np.repeat(active[offsets[:-1]], np.diff(offsets)))
    chosen = np.flatnonzero(active[offsets[:-1]])
    wordbits = np.packbits(solved[active] > 0, bitorder="little").view("<u8")
    ids = invert(wordbits, np.load(OUT / "lexicon.npy"), 64)
    local = np.r_[0, np.cumsum(np.diff(offsets)[chosen])]
    return chosen, local, ids


def timeline(book, intervals=1):
    if book not in ("alice", "oz") or intervals not in (1, 2, 4, 8, 16, 32, 64):
        raise ValueError("choose alice or oz and 1, 2, 4, 8, 16, 32 or 64 intervals")
    levels = np.load(OUT / f"{book}-bands.npy")
    chosen, offset, ids = ordered_symbols(book, levels, intervals)
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    return [
        dict(
            id=int(j),
            level=int(levels[j]),
            text=tok.decode(ids[offset[i] : offset[i + 1]].tolist(), skip_special_tokens=False),
        )
        for i, j in enumerate(chosen)
    ]


if __name__ == "__main__":
    import argparse
    import json

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("book", choices=["alice", "oz"])
    cli.add_argument("intervals", type=int, choices=[1, 2, 4, 8, 16, 32, 64])
    args = cli.parse_args()
    print(json.dumps(timeline(args.book, args.intervals), ensure_ascii=False, indent=2))
