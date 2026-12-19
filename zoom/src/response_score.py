"""Fixed causal contrasts, clustered paired draws and resampled best-in-family comparisons."""

import numpy as np

from .matching_score import draws
from .response_audit import CONTROLS, NODES, SOURCES, WRITE, check
from .response_display import Method, methods


def groups(labels):
    base = methods()
    check(list(labels[: len(base)]) == [m.name() for m in base])
    out = {}
    for i, m in enumerate(base):
        keys = ["any_audit"]
        if m.writer in CONTROLS:
            if m.format == "packed":
                keys.extend(["control", m.writer])
            if m.format in ("means", "center"):
                keys.append("plain_" + m.format)
        elif m.format in ("means", "center"):
            keys.append("response_" + m.format)
        else:
            if m.address == "draw33":
                if m.reader == "direct":
                    keys.append("direct")
                if m.reader == "draw33":
                    keys.append("draw33")
                if m.reader.startswith("grid"):
                    keys.append("grid")
                if m.reader.startswith("draw"):
                    keys.append("draw")
                if m.reader == "draw65537":
                    keys.append("draw65537")
            if m.address == m.reader == "direct":
                keys.append("direct_both")
            keys.append("all_packed_response")
        for k in keys:
            out.setdefault(k, []).append(i)
    for k, n in (
        ("draw", 44),
        ("grid", 44),
        ("control", 3),
        ("direct", 4),
        ("draw33", 4),
        ("all_packed_response", 184),
    ):
        check(len(out[k]) == n)
    return {k: np.array(ix) for k, ix in out.items()}


def fixed_pairs():
    contrasts = []
    menu = [m.name() for m in methods()]

    def name(w, a, r):
        return Method(w, a, r, "packed").name()

    def compare(effect, w, a, r, other, addr, z):
        contrasts.append((effect, name(w, a, r), name(other, addr, z)))

    for w in SOURCES:
        for a in WRITE:
            for n in NODES:
                for k in ("draw", "grid"):
                    compare("reader", w, a, k + str(n), w, a, "direct")
                compare("velocity", w, a, "draw" + str(n), w, a, "grid" + str(n))
            for k in ("draw", "grid"):
                for lo, hi in ((2, 33), (33, 65537), (2, 65537)):
                    compare("refine", w, a, k + str(hi), w, a, k + str(lo))
            for r in WRITE:
                for simple in CONTROLS:
                    compare("projection", w, a, r, simple, simple, simple)
        for r in ("direct", "draw33", "draw65537", "grid33"):
            compare("address", w, "draw33", r, w, "direct", r)
    for a in WRITE:
        for r in ("direct", "draw33", "draw65537", "grid33"):
            for w, d in ((SOURCES[1], SOURCES[0]), (SOURCES[3], SOURCES[2])):
                compare("writer", w, a, r, d, a, r)
    check(len(set(contrasts)) == len(contrasts))
    return [(e, menu.index(x), menu.index(y)) for e, x, y in contrasts]


def paired(owner, cluster, scope=None):
    if scope is None:
        scope = np.ones(len(owner), dtype=bool)
    check(scope.dtype == bool and len(scope) == len(owner) and scope.any())
    weights = draws(owner[scope], cluster)
    n = weights.sum(axis=1)
    check((n > 0).all())
    return np.vstack([np.ones((1, int(scope.sum()))) / scope.sum(), weights / n[:, None]])


def rate(left, right, simultaneous=1):
    diff = 100 * (left - right)
    check(len(diff) in (10001, 20001) and np.isfinite(diff).all())
    a = 0.025 / simultaneous
    lo, hi, wide_lo, wide_hi = np.quantile(diff[1:], [0.025, 0.975, a, 1 - a])
    return dict(
        first_pct=100 * left[0],
        second_pct=100 * right[0],
        delta_pp=diff[0],
        lo_pp=lo,
        hi_pp=hi,
        family_lo_pp=wide_lo,
        family_hi_pp=wide_hi,
        wins=int(np.sum(diff[1:] > 1e-10)),
        draws=len(diff) - 1,
    )


def changes(labels, data, fields, top, owner):
    check(len(labels) == data.shape[1] and len(owner) == len(data) == len(top))
    check(list(fields[1:4]) == ["any3", "complete8", "fraction8"])
    contrasts = fixed_pairs()
    moved = {(i, j): int(np.any(top[:, i] != top[:, j], axis=1).sum()) for _, i, j in contrasts}
    for cluster in ("questions", "books"):
        weights = paired(owner, cluster)
        for metric in ("any3", "complete8"):
            x = data[:, :, list(fields).index(metric)]
            observed = weights @ x
            for kind, i, j in contrasts:
                left, right = x[:, i], x[:, j]
                yield dict(
                    cluster=cluster,
                    part=kind,
                    metric=metric,
                    first=labels[i],
                    second=labels[j],
                    n=len(owner),
                    changed3=moved[i, j],
                    left_only=int(np.sum(left > right)),
                    right_only=int(np.sum(right > left)),
                    **rate(observed[:, i], observed[:, j]),
                )


def choices(outcome, labels, pools, weights):
    check(outcome.ndim == 2 and outcome.shape == (weights.shape[1], len(labels)))
    agg = weights @ outcome
    result = {}
    for k, index in pools.items():
        check(len(index) > 0)
        first = index[int(np.argmax(agg[0, index]))]
        result[k] = labels[first], np.max(agg[:, index], axis=1)
    return result


def compare_best(outcome, labels, pools, weights, simultaneous):
    chosen = choices(outcome, labels, pools, weights)
    pairs = [
        ("draw33", "direct"),
        ("draw65537", "draw33"),
        ("draw", "direct"),
        ("draw", "grid"),
        ("draw33", "control"),
        ("direct", "control"),
        ("direct_both", "control"),
        ("draw", "control"),
        ("all_packed_response", "control"),
        ("response_means", "plain_means"),
        ("response_center", "plain_center"),
        ("all_packed_response", "hidden"),
    ]
    for other in ("archive", "reference", "all"):
        if other in pools:
            pairs.extend(
                (k, other)
                for k in ("draw33", "draw", "direct", "control", "all_packed_response", "any_audit")
            )
    for i, j in pairs:
        left, first = chosen[i]
        right, second = chosen[j]
        yield dict(
            group=i,
            competitor=j,
            first=left,
            second=right,
            first_n=len(pools[i]),
            second_n=len(pools[j]),
            **rate(first, second, simultaneous),
        )
