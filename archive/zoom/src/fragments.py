"""Short windows with original word addresses. No book-specific parameters."""

import re

import numpy as np

ENDING = re.compile(r"""[.!?;:]["”’'\])]*$""")
CLAUSE = frozenset(
    "and but or how what which where when while whose who why after before whereas despite yet although because".split()
)


def passage(text):
    """Cover every source word once and prefer boundaries at punctuation."""
    w = text.split()
    if not w:
        raise ValueError("Empty text")
    cuts = [0]
    while cuts[-1] < len(w):
        i = cuts[-1]
        if len(w) - i <= 34:
            cuts.append(len(w))
            break
        valid = [j for j in range(i + 9, min(i + 40, len(w) - 7) + 1) if ENDING.search(w[j - 1])]
        end = min(valid, key=lambda j: abs(j - (i + 23))) if valid else i + 24
        cuts.append(end)
    return [(a, b) for a, b in zip(cuts[:-1], cuts[1:], strict=True)]


def question(text):
    """Clause boundaries plus overlapping ten-word windows, limited to eight fragments."""
    w = text.split()
    n = len(w)
    if n == 0:
        raise ValueError("Empty text")
    if n <= 10:
        return [(0, n)]
    splits = [0]
    for i in range(1, n):
        if (
            i - splits[-1] >= 4
            and n - i >= 4
            and (w[i].casefold() in CLAUSE or w[i - 1].endswith((",", ";", ":")))
        ):
            splits.append(i)
    splits.append(n)
    out = []
    if len(splits) > 2:
        out = [(i, j) for i, j in zip(splits[:-1], splits[1:], strict=True)]
    count = min(6, 1 + int(np.ceil((n - 10) / 6)))
    out.extend((i, i + 10) for i in np.rint(np.linspace(0, n - 10, count)).astype(int).tolist())
    out = sorted(set(out))
    if len(out) > 8:
        out = [out[i] for i in np.rint(np.linspace(0, len(out) - 1, 8)).astype(int)]
    return out


def windows(texts, query=False):
    a = question if query else passage
    ptr = [0]
    parts = []
    pieces = []
    for text in texts:
        words = text.split()
        nodes = a(text)
        parts.extend(nodes)
        pieces.extend(" ".join(words[i:j]) for i, j in nodes)
        ptr.append(len(parts))
    return np.array(ptr, dtype="i"), np.array(parts, dtype="i"), pieces


def quantize(x):
    """Per-vector reconstruction radius rounds upward to the next half value."""
    source = np.asarray(x, dtype="f")
    if source.ndim != 2 or len(source) == 0 or not np.isfinite(source).all():
        raise ValueError("Invalid source vectors")
    scale = (np.maximum(1e-6, np.abs(source).max(1)) / 127).astype("f2")
    scale = np.maximum(scale, np.float16(1e-6))
    code = np.rint(source / scale.astype("f")[:, None]).clip(-127, 127).astype("i1")
    approximate = decode(code, scale)
    radii = np.linalg.norm(source.astype("d") - approximate.astype("d"), axis=1)
    if not np.isfinite(radii).all():
        raise ValueError("Out of range")
    radius = np.nextafter(radii.astype("f2"), np.float16(np.inf))
    if not np.isfinite(radius).all() or (radius < radii).any():
        raise ValueError("Out of range")
    return code, scale, radius


def decode(code, scale):
    return code.astype("f") * scale.astype("f")[:, None]
