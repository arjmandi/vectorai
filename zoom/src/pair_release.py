"""Cohort and scoring checks on the two public Beam Retrieval rankings."""

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
CACHE = ROOT / "tmp"
PRIVATE = CACHE / "pair_release"
PRIMARY = "gate_10"
FILE = OUT / "pair_release_data.npz"
REPS = 10000
RELEASE = "authors"
COMPARE = (RELEASE, "beam2", "beam1", "both_strict", "gap_10", "gate_10_direct", "gate_25")


def require(ok, *args):
    if not ok:
        raise ValueError(args or ("Pair release check failed",))


def key(x):
    return hashlib.sha256(x.encode("utf-8")).hexdigest()


def read(k):
    with (OUT / f"{k}.csv").open() as f:
        return list(csv.DictReader(f))


def emit(k, records, mode):
    need = list(records)
    require(need and all(list(r) == list(need[0]) for r in need))
    buf = io.StringIO(newline="")
    fp = csv.DictWriter(buf, list(need[0]), lineterminator="\n")
    fp.writeheader()
    fp.writerows(need)
    name = "pair_release_" + k
    path = OUT / (name + ".csv")
    if mode == "export" and not path.exists():
        with path.open("xb") as f:
            f.write(buf.getvalue().encode())
    if mode == "replay":
        for v, w in zip(read(name), csv.DictReader(io.StringIO(buf.getvalue())), strict=True):
            require(list(v) == list(w))
            for col in v:
                if v[col] != w[col]:
                    require(not v[col].lstrip("-").isdigit() or not w[col].lstrip("-").isdigit())
                    require(np.isclose(float(v[col]), float(w[col]), atol=5e-9, rtol=2e-9), k, col)
    else:
        require(path.read_bytes() == buf.getvalue().encode(), k)


def freeze(a, mode):
    require(all(x.dtype.kind in "Uibfu" for x in a.values()))
    if mode == "export" and not FILE.exists():
        with FILE.open("xb") as f:
            np.savez_compressed(f, **a)
    with np.load(FILE, allow_pickle=False) as archive:
        require(set(archive.files) == set(a))
        for k, v in a.items():
            w = archive[k]
            require(w.dtype == v.dtype and np.array_equal(w, v), k)


def unique_object(items):
    result = dict(items)
    require(len(items) == len(result), "Duplicate IDs")
    return result


def lookup(data):
    x = json.loads(data, object_pairs_hook=unique_object)
    require(isinstance(x, dict) and len(x) > 0)
    require(
        all(
            isinstance(v, list)
            and len(v) > 0
            and all(type(i) is int for i in v)
            and len(set(v)) == len(v)
            for v in x.values()
        )
    )
    return x


def labels(qs):
    index = {}
    return np.asarray(
        [index.setdefault(" ".join(q.lower().split()), len(index)) for q in qs], np.int32
    )


def order(original, gold, prediction, sorting):
    """Match original integer indices to the frozen sorted local list without labels."""
    n = len(original)
    ids = list(range(n))
    ix = sorted(ids, key=lambda k: sorting(original[k]))
    inv = np.empty(n, int)
    inv[ix] = ids
    require(np.array_equal(np.asarray(ix)[inv], ids))
    a, b = set(gold), set(prediction)
    require(len(a) == len(b) == len(gold) == len(prediction) > 0)
    require(all(i in ids for i in (*gold, *prediction)))
    target = inv[np.asarray(gold)]
    chosen = inv[np.asarray(prediction)]
    overlap = len(a & b)
    require(len(set(target) & set(chosen)) == overlap)
    return target, chosen, overlap


def scores(pred, gold, n):
    """Accept p-by-query-by-two predictions. Count the number of supporting items."""
    require(pred.ndim == 3 and pred.shape[1:] == gold.shape == (len(n), 2))
    for x in (pred, gold):
        require(x.dtype.kind in "iu" and (x >= 0).all() and (x < n[:, None]).all())
        require(np.all(x[..., 0] != x[..., 1]))
    q = np.sort(pred, axis=-1)
    count = ((q == gold[:, 0:1]) | (q == gold[:, 1:2])).sum(-1)
    require(np.array_equal(count == 2, (q == np.sort(gold, axis=1)).all(-1)))
    return count.astype("u1")


def equality(x):
    """Per-question equality classes. Discard addresses and all strings."""
    codes = np.zeros(x.shape[:2], "u1")
    require(len(x) <= 255)
    for i, group in enumerate(np.sort(x, axis=2).transpose(1, 0, 2)):
        keys = {}
        for j, y in enumerate(group):
            codes[j, i] = keys.setdefault(tuple(y), len(keys))
    return codes


def rounded(n, centi):
    """Integer successes compatible with rounding a percentage to two decimals.

    Include both half-ties, so an impossibility never depends on which tie rule is used.
    """
    require(type(n) is int and n > 0 and type(centi) is int and 0 <= centi <= 10000)
    return [k for k in range(n + 1) if abs(20000 * k - 2 * n * centi) <= n]


def check_pair(n, em, f1):
    """Necessary and sufficient for one EM / F1 pair on a fixed two-set panel."""
    E = rounded(n, em)
    # Twice as many Bernoulli units for F1, each correct title contributes half.
    F = rounded(2 * n, f1)
    valid = [(e, f) for e in E for f in F if 2 * e <= f <= n + e]
    cap = min(100.0, 50 + 0.5 * (em + 0.5) / 100)
    return dict(
        n=n,
        em=em / 100,
        f1=f1 / 100,
        possible_exact="|".join(map(str, E)),
        possible_title_hits="|".join(map(str, F)),
        fixed_possible=len(valid),
        f1_max_after_rounding=cap,
        f1_min_after_rounding=max(0, (f1 - 0.5) / 100),
    )
