"""Access to exact quotations using the retained source text, with or without a side index."""

import csv
import io
import zlib
from dataclasses import dataclass

import numpy as np

from .guten import check
from .guten_clauses import Library
from .punct import Packed, Stream, ids, levels
from .scope_pair import OUT

RESIDENT = ("eager", "stream", "packed")
INFLATE = ("zlib_packed", "zstd_packed", "zstd_levels")
REBUILD = ("all_text", "touched_text")
ARMS = (*RESIDENT, *INFLATE, *REBUILD)
STAGES = ("first", "second")
SEED = 681400


def stored(shelf, mode):
    if mode in REBUILD:
        return None
    if mode in RESIDENT:
        return dict(eager=Library, stream=Stream, packed=Packed)[mode].build(shelf)
    check(mode in INFLATE)
    if mode == "zstd_levels":
        value = levels(shelf)
    else:
        from .native import extension

        value = extension("punct").pack(levels(shelf))
    if mode == "zlib_packed":
        return zlib.compress(value.tobytes(), 6)
    import zstandard

    return zstandard.ZstdCompressor(level=3, threads=0).compress(value.tobytes())


def space(x):
    return 0 if x is None else len(x) if isinstance(x, bytes) else x.bytes


def reopen(shelf, mode, value):
    if mode in RESIDENT:
        return value
    if mode == "all_text":
        check(value is None)
        return Stream.build(shelf)
    check(mode in INFLATE)
    if mode == "zlib_packed":
        buf = zlib.decompress(value)
    else:
        import zstandard

        buf = zstandard.ZstdDecompressor().decompress(value)
    if mode == "zstd_levels":
        v = np.frombuffer(buf, "i1")
        check(v.shape == (shelf.n + 1,))
        return Stream(shelf, v, (v >= 3).cumsum(dtype="i4"), (v > 0).cumsum(dtype="i4"))
    return Packed.restore(shelf, np.frombuffer(buf, "u8").reshape(-1, 2))


@dataclass(frozen=True)
class Local:
    chunks: list
    ptr: np.ndarray
    begin: np.ndarray
    end: np.ndarray
    parent: np.ndarray
    left: np.ndarray
    right: np.ndarray


def subset(s, request):
    """Preserve each requested passage once. Keep the original request order and repeats."""
    take = ids(request, len(s.left))
    check(len(take) > 0)
    keys, parents = np.unique(s.parent[take], return_inverse=True)
    words = s.ptr[keys + 1] - s.ptr[keys]
    ptr = np.cumsum(np.r_[0, words], dtype="i4")
    shift = s.ptr[keys] - ptr[:-1]
    absolute = shift[parents]
    where = np.arange(ptr[-1], dtype="i4") + np.repeat(shift, words)
    view = Local(
        [s.chunks[j] for j in keys],
        ptr,
        s.begin[where],
        s.end[where],
        parents.astype("i4"),
        s.left[take] - absolute,
        s.right[take] - absolute,
    )
    return view, absolute


def visit(shelf, mode, value, keys, read):
    if mode != "touched_text":
        return read(reopen(shelf, mode, value), keys)
    check(value is None)
    if len(keys) == 0:
        return read(Stream.build(shelf), keys)
    view, shift = subset(shelf, keys)
    response = read(Stream.build(view), np.arange(len(keys), dtype="i4"))
    group, interval = response[:2]
    interval += shift[group, None]
    return response


def order(book, stage):
    check(stage in STAGES)
    p = np.random.default_rng(SEED + int(book)).permutation(len(ARMS)).tolist()
    a = [p[i:] + p[:i] for i in range(len(ARMS))]
    keys = [row for row in a] + [row[::-1] for row in a[::-1]]
    if stage == "second":
        keys = [row[::-1] for row in keys]
    return [[ARMS[k] for k in row] for row in keys]


def rows(tag):
    with (OUT / f"punct_price_{tag}.csv").open() as f:
        return list(csv.DictReader(f))


def emit(tag, records, mode):
    check(mode in ("export", "verify", "replay") and records)
    stream = io.StringIO()
    w = csv.DictWriter(stream, list(records[0]), lineterminator="\n")
    w.writeheader()
    for r in records:
        check(list(r) == list(records[0]))
        w.writerow(r)
    p = OUT / f"punct_price_{tag}.csv"
    if mode == "export" and not p.exists():
        with p.open("xb") as f:
            f.write(stream.getvalue().encode())
    if mode == "replay":
        for i, (before, after) in enumerate(
            zip(rows(tag), csv.DictReader(io.StringIO(stream.getvalue())), strict=True)
        ):
            check(list(before) == list(after))
            for k, x in before.items():
                y = after[k]
                if x != y:
                    check(
                        not (x.lstrip("-").isdigit() and y.lstrip("-").isdigit()), str((tag, k, i))
                    )
                    check(np.isclose(float(x), float(y), atol=5e-10, rtol=3e-9))
    else:
        check(p.read_bytes() == stream.getvalue().encode())
