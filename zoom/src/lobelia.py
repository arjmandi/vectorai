"""Train-only contrast sets and a private English encoder for individual premise/question pairs."""

import subprocess
from difflib import SequenceMatcher

import numpy as np

from .data import CACHE
from .guten import check
from .lilac import SPLITS
from .myrtle_data import Panel
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals

HOME = CACHE / "lobelia"
BACKBONE = HOME / "reader"
REPO = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
PIN = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"
FILES = {
    "config.json": "a6c616d6dabeacf90fd0e776c741d3f0f30a05533ccf0bd3b5b62e94cfaa8d57",
    "tokenizer.json": "05402ffae6dd382a8491b1d29bfc139bec5d332662e86a026f433ce54c25c202",
    "model.safetensors": "06d6fd89edd4f97816831626daafbdb0b029cf63bae8edc0bccab1d64e2e7707",
}


def origin(fetch=False):
    if fetch:
        BACKBONE.mkdir(parents=True, exist_ok=True)
    for k, expected in FILES.items():
        p = BACKBONE / k
        if not p.exists() and fetch:
            url = f"https://huggingface.co/{REPO}/resolve/{PIN}/{k}"
            q = p.with_suffix(".partial")
            subprocess.run(
                ["curl", "-fLsS", "--retry", "3", "--max-time", "300", url, "-o", str(q)],
                check=True,
            )
            check(digest(q) == expected)
            q.replace(p)
        check(digest(p) == expected)
    check(
        digest(CACHE / "nli" / "buckets.npy")
        == "d27d1bc872eee2d5b83f2570c63ebd1a23308a73090e7de8fd2d0419fa80df4c"
    )


def path(part):
    check(part in SPLITS)
    return HOME / (part + "_inputs.npz")


def panel(part):
    check_seals("LOBELIA-INPUTS")
    (r,) = [k for k in table("lobelia_inputs") if k["part"] == part]
    check(digest(path(part)) == r["sha"])
    with np.load(path(part)) as z:
        a = Panel(**dict(z))
    check(a.lookup.shape == (SPLITS[part][0], 4) and len(a.length) == int(r["sequences"]))
    check(a.length.max() <= 512 and a.ptr[0] == 0 and a.ptr[-1] == len(a.ids))
    return a


def align(a, b):
    """Positions not inside a common matching run. Order by token sequence to remove left/right preference."""
    if a > b:
        v, u = align(b, a)
        return u, v
    x = np.ones(len(a), bool)
    y = np.ones(len(b), bool)
    for t in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        x[t.a : t.a + t.size] = False
        y[t.b : t.b + t.size] = False
    return x, y


def move(x):
    """Prefer a disjoint cyclic translation. Break ties in favor of a half-premise shift."""
    if not x.any():
        return x
    n = len(x)
    order = np.flatnonzero(x)
    overlaps = np.bincount(((order[:, None] - order[None, :]) % n).ravel(), minlength=n)
    candidates = np.flatnonzero(overlaps == overlaps.min())
    shift = candidates[np.argmin(abs(2 * candidates - n))]
    z = np.roll(x, shift)
    check(z.sum() == x.sum() and (x & z).sum() == overlaps.min())
    return z


def marks(ids):
    """Only for groups of four training versions. Never mark specials or question tokens."""
    check(ids.ndim == 2 and len(ids) % 4 == 0)
    sections = []
    for row in ids:
        i = np.flatnonzero(row == 2)
        check(row[0] == 1 and len(i) == 2 and i[0] < i[1])
        sections.append((tuple(row[1 : i[0]]), tuple(row[i[0] + 1 : i[1]])))
    z = np.zeros((len(ids), 4, ids.shape[1]), bool)
    shifted = np.zeros_like(z)
    for i, (a, q) in enumerate(sections):
        for j in range(i % 4 + 1, 4):
            k = i // 4 * 4 + j
            b, r = sections[k]
            check(q == r)
            x, y = align(a, b)
            for u, v, mask in ((i, j, x), (k, i % 4, y)):
                z[u, v, 1 : 1 + len(mask)] = mask
                shifted[u, v, 1 : 1 + len(mask)] = move(mask)
    check(np.array_equal(z.sum(-1), shifted.sum(-1)))
    return z, shifted


def eligibility(y, m):
    """Every unordered supported, visibly different pair with unequal answers."""
    a = y.reshape(-1, 4)
    h = m.any(-1).reshape(len(a), 4, 4)
    keep = (a[:, :, None] >= 0) & (a[:, None, :] >= 0) & (a[:, :, None] != a[:, None, :])
    return np.triu(keep & (h | h.transpose(0, 2, 1)), 1)
