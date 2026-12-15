"""Reprice 635 static depth and readout combinations in each resampled population."""

import numpy as np

from src.frontier import upper

from .access_eval import load
from .common import write
from .forum_eval import store
from .forum_index import TEST
from .forum_invoice import samples

TARGETS = ("fixed_tokens", "direct", "full_16")
OTHERS = (
    "same_tokens",
    "early_tokens",
    "local_tokens",
    "fixed_calls",
    "full_8",
    "full_32",
    "titles",
    "control",
    "spot",
    "area",
    "integral",
    "opening",
    "updated",
    "blind",
    "primary_spot",
    "primary_prior",
    "primary_area",
    "primary_coarse",
)


def compare(data, keys, m, main, extra=False):
    y, c, w, lc, lw = data
    match = np.array(
        [
            i
            for i, k in enumerate(keys[:m])
            if k.startswith("single_") and k.rsplit("_", 2)[1] == main.readout
        ]
    )
    assert len(match) == 99
    fixed = upper(w[:, :m], y[:, :m], w[:, m:])
    table = {
        "fixed_tokens": fixed.value,
        "fixed_calls": upper(c[:, :m], y[:, :m], c[:, m:]).value,
        "same_tokens": upper(w[:, match], y[:, match], w[:, m:]).value,
        "early_tokens": upper(w[:, :239], y[:, :239], w[:, m:]).value,
        "local_tokens": lw,
        "local_calls": lc,
    }
    output = {}
    for i, k in enumerate(keys[m:]):
        name, limit = k.split("|")
        if name == "gradient":
            other = (*TARGETS, *OTHERS)
        elif name == "matched_update":
            other = ("matched_blind", "primary_spot", "primary_prior")
        elif name in ("direct", "primary_area", "primary_spot", "area", "spot", "integral"):
            other = ("fixed_tokens", "full_16", "same_tokens", "titles", "primary_prior")
        else:
            continue
        for base in other:
            if base in table:
                ref = table[base][:, i]
            else:
                j = keys.index(base if base in keys else base + "|" + limit)
                ref = y[:, j]
            key = (name, float(limit), base)
            info = {}
            if extra:
                mix = base == "fixed_tokens"
                info = dict(
                    method=name,
                    limit=float(limit),
                    comparison=base,
                    primary=name == "gradient" and limit == "0.5" and base in TARGETS,
                    score=y[0, m + i],
                    control=ref[0],
                    calls=c[0, m + i],
                    tokens=w[0, m + i],
                    left=keys[fixed.left[0, i]] if mix else "",
                    right=keys[fixed.right[0, i]] if mix else "",
                    mix=round(fixed.weight[0, i], 10) if mix else "",
                )
            output[key] = (info, y[:, m + i] - ref)
    return output


def run(count=5000, save=True):
    rng = np.random.default_rng(411876)
    _, all_roles = load()
    main = all_roles["gradient"]
    panels = []
    names = []
    sizes = []
    common = None
    for task in TEST:
        with np.load(store(task, "access")) as f:
            if not names:
                names = f["keys"].tolist()
                m = int(f["nfixed"])
            assert names == f["keys"].tolist() and m == int(f["nfixed"])
            x = [np.ascontiguousarray(f[k], "d") for k in ("ndcg", "calls", "tokens")]
        z = samples(x, "access", names, m, rng, count)
        sizes.append(len(x[0]))
        if common is None:
            common = [np.zeros_like(u) for u in z]
        for j, t in enumerate(z):
            common[j] += t / len(TEST)
        panels.append([a[0].copy() for a in z])
        print(task, sizes[-1], len(names), m, flush=True)
        del x, z
    n = len(panels)
    weights = np.vstack(
        [
            np.ones(n) / n,
            (np.ones((n, n)) - np.eye(n)) / (n - 1),
            rng.multinomial(n, np.full(n, 1 / n), size=count) / n,
        ]
    )
    draws = [weights @ np.stack(a) for a in zip(*panels, strict=True)]
    national = compare(draws, names, m, main, True)
    del draws
    within = compare(common, names, m, main)
    rows = []
    for key, (row, t) in national.items():
        w = within[key][1]
        assert abs(t[0] - w[0]) < 1e-10
        leave = t[1 : n + 1]
        row.update(
            n=sum(sizes),
            communities=n,
            repeats=count,
            difference=t[0],
            drop_min=leave.min(),
            drop_max=leave.max(),
            critical=TEST[leave.argmin()],
        )
        for axis, values in [("domain", t[1 + n :]), ("query", w[1:])]:
            qs = np.quantile(values, [0.025, 0.975, 0.025 / 3, 1 - 0.025 / 3])
            for k, value in zip(("lo", "hi", "family_lo", "family_hi"), qs, strict=True):
                row[axis + "_" + k] = value
        if row["primary"]:
            print(
                row["comparison"],
                *[
                    round(row[k], 6)
                    for k in (
                        "score",
                        "control",
                        "difference",
                        "domain_family_lo",
                        "domain_family_hi",
                    )
                ],
                flush=True,
            )
        rows.append(row)
    if save:
        write("access_diff", rows)


if __name__ == "__main__":
    run()
