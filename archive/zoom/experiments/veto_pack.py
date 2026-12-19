"""Lossless public geometry for the full phrase lists, with exact byte reconstruction."""

import sys
import tempfile
from hashlib import sha256
from pathlib import Path

import numpy as np

from src.data import OUT
from src.guten import check
from src.velocity_store import check_seals

from .veto_inputs import FILE

TARGET = OUT / "veto-edges.npz"
ATOMS = OUT / "guten-atoms.npz"
ROOT = Path(__file__).resolve().parents[1]
LEFT = 111
LENGTH = 320


def widths(ref):
    ids, pos = np.unique(ref.ravel(), return_index=True)
    check(np.array_equal(ids, np.arange(len(ids))))
    with np.load(ATOMS) as a:
        raw = a["width"]
    v = raw.ravel()[pos]
    check((v > 0).all() and (v <= 96).all() and np.array_equal(v[ref], raw))
    return v


def encode(ends, ptr, size):
    check(ends.dtype == np.dtype("<i2") and int(ptr[-1]) == len(ends) and len(ptr) == len(size) + 1)
    bits = np.zeros((len(size), LENGTH), "u1")
    for start in range(0, len(size), 512):
        last = min(start + 512, len(size))
        ids = np.repeat(np.arange(start, last), np.diff(ptr[start : last + 1]))
        pair = ends[ptr[start] : ptr[last]]
        core = (pair[:, 0] == 0) & (pair[:, 1] == size[ids])
        check(
            core.sum() == last - start
            and np.array_equal(np.unique(ids[core]), np.arange(start, last))
        )
        offsets = pair[~core].astype("i4") + LEFT
        check(((offsets >= 0) & (offsets < LENGTH)).all())
        bits[ids[~core, None], offsets] = 1
    return np.packbits(bits, axis=1)


def decode(bits, size):
    check(bits.shape == (len(size), 40) and bits.dtype == np.dtype("u1"))
    parts = []
    ptr = [0]
    for mask, width in zip(np.unpackbits(bits, axis=1), size, strict=True):
        x = np.flatnonzero(mask).astype("i4") - LEFT
        # The core is contained in a single source passage, so all of its
        # punctuation endpoints can be paired within that same passage.
        a, b = x[:, None], x[None, :]
        midpoint = (a + b - 1) // 2
        keep = (a < b) & (b - a <= 224) & (midpoint >= 0) & (midpoint < width)
        r, c = np.nonzero(keep)
        spans = np.column_stack((x[r], x[c])).astype("<i2")
        before = (spans[:, 0] < 0) | ((spans[:, 0] == 0) & (spans[:, 1] < width))
        point = int(before.sum())
        if point >= len(spans) or spans[point, 0] != 0 or spans[point, 1] != width:
            spans = np.insert(spans, point, [0, width], axis=0)
        parts.append(spans)
        ptr.append(ptr[-1] + len(spans))
    return np.asarray(ptr, "<i4"), np.vstack(parts)


def pack():
    check_seals("VETO-INPUTS")
    with np.load(FILE) as z:
        ref = z["ref"]
        a = encode(z["ends"], z["ptr"], widths(ref))
        with TARGET.open("xb") as h:
            np.savez_compressed(h, books=z["books"], src=z["src"], ref=ref, bits=a)


def unpack(repair):
    expected = (ROOT / "VETO-INPUTS.sha256").read_text().split()[0]
    with np.load(TARGET) as f:
        keep = {k: f[k] for k in ("books", "src", "ref")}
        ptr, ends = decode(f["bits"], widths(keep["ref"]))
    with tempfile.TemporaryFile() as out:
        np.savez_compressed(out, **keep, ptr=ptr, ends=ends)
        out.seek(0)
        value = out.read()
    check(sha256(value).hexdigest() == expected)
    if repair and not FILE.exists():
        with FILE.open("xb") as dest:
            dest.write(value)
    if FILE.exists():
        check_seals("VETO-INPUTS")
        check(FILE.read_bytes() == value)
    print(
        "verified",
        len(ends),
        "pairs from",
        TARGET.stat().st_size,
        "bytes, restored",
        len(value),
        "bytes",
        expected,
    )


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"], ["restore"]))
    check_seals("GUTEN-CERTIFICATES", "VETO-PACK-CODE")
    if sys.argv[1] == "export":
        pack()
    else:
        check_seals("VETO-PACK")
    unpack(sys.argv[1] == "restore")
