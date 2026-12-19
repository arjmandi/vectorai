"""Position choice under an internal model and overlap with a human answer are separate."""

import numpy as np

from .beacon import require
from .dice import MODES, WIDTHS
from .halo import TIMES
from .halo_grade import STEPS

POLICIES = ("pointer", "exact", "dense", *(f"{mode}_{h}" for h in WIDTHS for mode in MODES))
CUTS = (*STEPS, 100)
M = (
    ("exact", "pointer"),
    ("adi_6", "linear_6"),
    ("adi_3", "linear_3"),
    ("adi_6", "exact"),
    ("linear_6", "exact"),
)
BASE = (
    "original",
    "reader",
    "f1",
    "late",
    "hard",
    "positive",
    "negative",
    "changed",
    "better",
    "worse",
)


def record(t, act, quality, ref, article, flags):
    cuts = list(act["cuts"])
    n = len(article)
    require(
        t in TIMES
        and n == 3072
        and np.isfinite(ref).all()
        and ref.shape == (n,)
        and tuple(quality) == POLICIES
        and act["cuts"].shape == (4, n)
        and act["cuts"].dtype == bool
        and (np.sum(cuts, 1) == n * np.array(STEPS) // 100).all()
        and (np.diff(np.asarray(cuts, int), axis=0) >= 0).all()
        and flags.shape == (n, 4)
        and flags.dtype == bool,
        "Unknown sample",
    )
    original = quality["pointer"]
    groups = np.unique(article, return_inverse=True)[1]
    require(groups.max() == 47, "Wrong article grouping")
    rows = []
    for policy, v in quality.items():
        require(v.shape == (n,) and v.min() >= 0 and v.max() <= 1, "Invalid quality")
        difference = v - original
        changed = (act[policy] != act["pointer"]).any(1)
        require(not np.any(~changed & (difference != 0)), "Grade changed on same interval")
        for pct, skip in zip(CUTS, [*cuts, np.ones(n, bool)], strict=True):
            current = np.where(skip, v, ref)
            earlier = np.where(skip, original, ref)
            delta = current - ref
            late, hard = flags[:, 2:].T
            for g in range(48):
                ids = groups == g
                first = skip & ids
                out = dict(
                    strength=t,
                    policy=policy,
                    pct=pct,
                    article=g,
                    n=int(ids.sum()),
                    left=int(first.sum()),
                    n_late=int((late & ids).sum()),
                    n_hard=int((hard & ids).sum()),
                    original=earlier[ids].sum(),
                    reader=ref[ids].sum(),
                    f1=current[ids].sum(),
                    late=delta[late & ids].sum(),
                    hard=delta[hard & ids].sum(),
                    positive=np.maximum(delta[ids], 0).sum(),
                    negative=np.minimum(delta[ids], 0).sum(),
                    changed=int(changed[first].sum()),
                    better=int((difference[first] > 0).sum()),
                    worse=int((difference[first] < 0).sum()),
                )
                rows.append(out)
    return rows


def analyze(rows, draws=10000, seed=83591):
    grouped = {}
    for r in rows:
        key = (float(r["strength"]), r["policy"], int(r["pct"]))
        grouped.setdefault(key, []).append(r)
    require(len(grouped) == len(TIMES) * len(POLICIES) * len(CUTS), "Wrong set of comparisons")
    weights = np.vstack(
        [np.ones(48), np.random.default_rng(seed).multinomial(48, np.full(48, 1 / 48), size=draws)]
    )
    table = []
    changes = []
    for t in TIMES:
        for pct in CUTS:
            dist = {}
            expected = None
            for label in POLICIES:
                a = grouped[t, label, pct]
                require([int(r["article"]) for r in a] == list(range(48)), "Missing articles")
                n, left, late, hard = (
                    sum(int(r[k]) for r in a) for k in ("n", "left", "n_late", "n_hard")
                )
                require(
                    n == 3072 and left == n * pct // 100 and (late, hard) == (131, 60), "Wrong cut"
                )
                common = [
                    (int(r["n"]), int(r["left"]), float(r["reader"]), float(r["original"]))
                    for r in a
                ]
                if expected is None:
                    expected = common
                require(common == expected, "Comparison rows changed")
                values = {k: sum(float(r[k]) for r in a) for k in BASE}
                read = values["reader"]
                require(
                    abs(values["f1"] - read - values["positive"] - values["negative"]) < 1e-8
                    and values["better"] + values["worse"] <= values["changed"] <= left,
                    "Wrong change",
                )
                result = dict(
                    strength=t,
                    pct=pct,
                    policy=label,
                    n=n,
                    left=left,
                    reads=8 * (n - left),
                    original=values["original"] / n,
                    reader=read / n,
                    f1=values["f1"] / n,
                    change=(values["f1"] - values["original"]) / n,
                    delta=(values["f1"] - read) / n,
                    late=values["late"] / late,
                    hard=values["hard"] / hard,
                    positive=values["positive"] / n,
                    negative=values["negative"] / n,
                    changed=int(values["changed"]),
                    better=int(values["better"]),
                    worse=int(values["worse"]),
                )
                table.append(result)
                if label in {key for pair in M for key in pair}:
                    result = weights @ np.array(
                        [[float(r["f1"]), float(r["reader"]), float(r["n"])] for r in a]
                    )
                    dist[label] = (result[:, 0] - result[:, 1]) / result[:, 2]
            for first, other in (*M, ("exact", "reader")):
                z = dist[first] - (dist[other] if other != "reader" else 0.0)
                lo, hi = np.quantile(z[1:], [0.025, 0.975])
                changes.append(
                    dict(
                        strength=t,
                        pct=pct,
                        policy=first,
                        control=other,
                        difference=z[0],
                        lo=lo,
                        hi=hi,
                        draws=draws,
                    )
                )
    return table, changes
