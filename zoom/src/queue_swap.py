"""Frozen component replacements in the full 10,000-request queue.

No live runtime dependency is needed to reproduce the aggregate comparisons.
"""

import csv
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
CACHE = ROOT / "tmp" / "queue_swap"
PANELS = ("part1", "part2", "part3")
REPS = (1, 2)
ORIGINAL = (
    "queue",
    "bound",
    "length",
    "independent",
    "vote",
    "selective",
    "one",
    "mixture",
    "earlier",
    "eight",
)
BRANCHES = ("exchange_step", "exchange_zero", "step", "radius")
PURE = (
    "radius_step",
    "radius_selective",
    "radius_independent",
    "radius_fixed",
    "site_independent",
    "site_fixed",
)
GAPS = ("adaptive_cosine", "adaptive_prior")
ARMS = ORIGINAL + BRANCHES + PURE + GAPS
DIRECT = ("earlier", "eight", *PURE, *GAPS)
CORE = "queue"
REFERENCE = "eight"
MAIN = ("eight", "queue", "earlier", "selective", "independent", *BRANCHES, *PURE, *GAPS)


def check(test, *info):
    if not test:
        raise ValueError(info or ("Inconsistent live queue comparison",))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pins(*names):
    for name in names:
        lines = (ROOT / (name + ".sha256")).read_text().splitlines()
        check(lines, name)
        for line in lines:
            digest, path = line.split("  ", 1)
            check(sha(ROOT / path) == digest, "modified", name, path)


def read(name):
    with (OUT / f"queue_swap_{name}.csv").open() as f:
        return list(csv.DictReader(f))


def emit(name, data, mode):
    check(mode in ("export", "verify", "replay") and data)
    check(all(list(t) == list(data[0]) for t in data))
    path = OUT / f"queue_swap_{name}.csv"
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(data[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(data)
    if mode == "export" and not path.exists():
        with path.open("xb") as f:
            f.write(buf.getvalue().encode())
    if mode != "replay":
        check(path.read_bytes() == buf.getvalue().encode(), path)
    else:
        for i, (before, after) in enumerate(
            zip(read(name), csv.DictReader(io.StringIO(buf.getvalue())), strict=True)
        ):
            check(list(before) == list(after))
            for k, x in before.items():
                y = after[k]
                if x != y:
                    check(not (x.lstrip("-").isdigit() and y.lstrip("-").isdigit()), path, i, k)
                    check(np.isclose(float(x), float(y), atol=5e-8, rtol=1e-8), path, i, k, x, y)


@dataclass(frozen=True)
class Plan:
    service: str
    spatial: str = "field"
    proposal: str = "original"
    trained: bool = False
    external: str = ""

    @property
    def category(self):
        if self.service == "eight":
            return "direct"
        if self.service == "earlier":
            return "single"
        return "field"


def recipe(name):
    check(name in ARMS, name)
    if name in ORIGINAL:
        return Plan(name)
    if name in GAPS:
        return Plan("eight", external=name)
    if name in BRANCHES:
        return Plan(
            "queue",
            "box" if name == "radius" else "field",
            "original" if name == "radius" else name,
        )
    kind, rule = name.split("_")
    service = dict(fixed="one", step="queue", selective="selective", independent="independent")[
        rule
    ]
    return Plan(
        service,
        "box" if kind == "radius" else "single",
        "step" if rule in ("step", "selective") else "none",
        True,
    )


def order(job, rep):
    check(job in ("pilot", *PANELS) and rep in REPS)
    rng = np.random.default_rng(692442 + ("pilot", *PANELS).index(job))
    keys = tuple(map(str, rng.permutation(ARMS)))
    return keys if rep == 1 else keys[::-1]


def largest_gap(score):
    """First largest adjacent gap, inclusive prefix, no ignored rows or tail."""
    n, m = score.shape
    check(n > 0 and m == 8 and np.isfinite(score).all())
    index = np.argsort(-score, axis=1, kind="stable")
    v = np.take_along_axis(score, index, axis=1)
    count = 1 + np.argmin(np.diff(v, axis=1), axis=1)
    keep = np.arange(m)[None, :] < count[:, None]
    return index, keep, count


def cosine(q, d):
    """Use the precise eight candidates offered to the other services."""
    check(q.shape == (len(q), 384) and d.shape == (len(q), 8, 384))
    dots = np.einsum("nd,nkd->nk", q, d)
    scale = np.linalg.norm(q, axis=1)[:, None] * np.linalg.norm(d, axis=2)
    check((scale > 0).all())
    s = dots / scale
    check(np.all(np.abs(s) <= 1.00001))
    return s


def select(score):
    ids, chosen, count = largest_gap(score)
    q, j = np.nonzero(chosen)
    k = ids[q, j]
    check(np.array_equal(np.bincount(q), count))
    return q, k, count
