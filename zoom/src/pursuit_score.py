"""Expand the exact equal-storage menu without allowing a failed or missing head."""

import numpy as np

from .matching_read import PROBES
from .matching_release import check
from .matching_score import MIXES, aggregate, champions, draws, effect, errors, joined


def merge(panel, original, extra, inventory):
    names = {r["record"]: int(r["complete"]) for r in inventory}
    check(len(names) == len(inventory) and not set(panel.methods) & set(names))
    for r in inventory:
        check(int(r["bytes_per_complete_book"]) == 399360 and int(r["total_heads"]) == 48)
        check(int(r["valid_heads"]) + len(r["missing"].split()) == 48)
        check(int(r["complete"]) == int(not r["missing"]))
    result = joined(dict(**vars(panel), strength=PROBES), extra)
    methods = result.methods
    check(methods[: len(panel.methods)] == panel.methods)
    indices = set(range(len(panel.methods), len(methods)))
    check({methods[i] for i in indices} == {k for k, v in names.items() if v} and indices)
    groups = {k: set(v) for k, v in original.items()}
    for k in ("competitors", "all_direct", "same_bytes", "with_mask", "published"):
        groups["before_" + k] = groups[k].copy()
    for i in indices:
        k = methods[i]
        check(k not in groups and k.startswith(("omp_fast_", "omp_full_")))
        groups[k] = {i}
        for g in ("competitors", "all_direct", "same_bytes", "with_mask", "omp"):
            groups.setdefault(g, set()).add(i)
        family = k.split("_")[1]
        groups.setdefault("omp_" + family, set()).add(i)
        if k.endswith("_paper"):
            groups.setdefault("omp_fixed", set()).add(i)
            groups["published"].add(i)
        if "_fp_" in k:
            groups.setdefault("omp_adjusted", set()).add(i)
    check(groups["same_bytes"] == groups["derivative"] | groups["all_direct"])
    check(not groups["derivative"] & groups["all_direct"])
    check(groups["all_direct"] == groups["values"] | groups["competitors"])
    check(
        groups["with_mask"] == groups["same_bytes"] | groups["direct"] == set(range(len(methods)))
    )
    return result, {k: np.array(sorted(ix), dtype=int) for k, ix in groups.items()}


def contrasts(panel, groups):
    pairs = [
        ("derivative", "all_direct"),
        ("derivative", "published"),
        ("derivative", "competitors"),
        ("derivative", "omp"),
        ("values", "omp"),
        ("omp", "before_competitors"),
        ("same_bytes", "before_same_bytes"),
    ]
    ends = [
        ("field256", "all_direct"),
        ("field256", "omp"),
        ("values", "competitors"),
        ("fixed_slope256", "omp"),
        ("direct256", "omp"),
        ("fixed_ordinary256", "omp"),
        ("omp_adjusted", "omp_fixed"),
        ("omp_full", "omp_fast"),
        ("derivative", "omp_fixed"),
        ("values", "omp_fixed"),
        ("omp_fixed", "before_published"),
    ]
    for cluster in ("questions", "books"):
        scales = draws(panel.owner, cluster)
        for metric, tot in zip(
            ("response", "contrast"), aggregate(scales, panel.totals), strict=True
        ):
            for rate in MIXES:
                compare = pairs + (ends if rate in (0, 1) else [])
                live = [(u, v) for u, v in compare if u in groups and v in groups]
                raw = errors(tot, rate)
                selected = {
                    k: champions(raw, groups[k], panel.methods)
                    for k in sorted({k for t in live for k in t})
                }
                for u, v in live:
                    yield dict(
                        cluster=cluster,
                        metric=metric,
                        strong_share=rate,
                        first_set=u,
                        second_set=v,
                        first_count=len(groups[u]),
                        second_count=len(groups[v]),
                        **effect(selected[u], selected[v]),
                    )
                del selected, raw
