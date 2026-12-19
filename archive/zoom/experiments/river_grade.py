"""Verify live receipts and compare work-weighted quality, cost and depth policies."""

from collections import Counter

import numpy as np

from src.edge_data import digest
from src.frontier import upper
from src.last_grade import complete
from src.rapid_grade import FIELDS
from src.rapid_service import BM, DIMS, DIRECT, FULL
from src.rapid_service import VARIABLE as RIVALS
from src.river import ANCHOR, LEAD, LOCAL, STATIC, VARIABLE, M, Plan
from src.river_service import LAYERS, QUICK, REPLICATE, SIMPLE, TEACHER, issues
from src.shelves_grade import resamples
from src.shelves_grade import titles as work_means
from src.vertex_data import TOTAL, text, titles
from src.vertex_score import indices
from src.vertex_study import verify

from .common import write
from .hop_eval import Evidence
from .rapid_training import HOME as BEFORE
from .river_clock import competitors, target
from .river_val import check_law, inputs, read
from .role_score import file
from .volume_data import full, gold

SEED, DRAWS = 80532, 20000


def audit(b, menu, ref, x):
    fn = target("test", b)
    n = len(x["questions"])
    size = len(menu)
    if (
        int(ref["book"]) != b
        or digest(fn) != ref["sha256"]
        or digest(text(b)) != ref["source"]
        or int(ref["n"]) != n
        or int(ref["calls"]) != 2 * n * size
    ):
        raise ArithmeticError("Unexpected call manifest")
    with np.load(fn, allow_pickle=False) as t:
        if tuple(t["names"]) != tuple(menu) or tuple(t["columns"]) != DIMS:
            raise ValueError("Check measurement menu")
        key, m = t["keys"], t["metrics"]
    if (
        key.shape != (n, size, 8)
        or key.dtype != np.uint16
        or key.max() >= len(x["docs"])
        or np.any(np.diff(np.sort(key, axis=-1), axis=-1) == 0)
        or m.shape != (2, n, size, len(DIMS))
        or m.dtype != np.int64
        or m.min() < 0
        or m[..., 0].min() <= 0
        or abs(float(ref["seconds"]) - m[..., 0].sum() * 1.0e-9) > 1e-8
        or any(m[r, i, j, -1] != step for r, i, j, step in issues(b, n, size))
    ):
        raise ArithmeticError("Invalid answer receipts")
    np.testing.assert_array_equal(m[0, ..., 5:9], m[1, ..., 5:9])
    np.testing.assert_array_equal(m[..., 0], m[..., 1:5].sum(-1))
    byte = np.array([len(s.encode()) for s in x["docs"]])
    np.testing.assert_array_equal(m[0, ..., 8], byte[key].sum(-1))
    for j, p in enumerate(menu.values()):
        depth, positions, total = m[0, :, j, 5:8].T
        if (
            np.any(depth > total)
            or np.any(positions < 3 * depth)
            or np.any(positions > 300 * depth)
        ):
            raise ArithmeticError("Invalid observation count")
        if isinstance(p, Plan):
            if np.any(total != M) or (p in VARIABLE and np.any(depth > 128)):
                raise ArithmeticError("Invalid static proposal set")
            if p not in VARIABLE and np.any(depth != p.depth):
                raise ArithmeticError("Invalid purchase")
        elif isinstance(p, str):
            expected = int(p.split("_")[1]) if p in QUICK else M
            d = M if p == REPLICATE or p in LAYERS else 0
            if np.any(total != expected) or np.any(depth != d):
                raise ArithmeticError("Invalid number of proposed paragraphs")
        else:
            width = len(byte) if p in (BM, FULL) else p.depth
            if (
                np.any(total != width)
                or (p == BM and np.any(depth))
                or (p != BM and p not in RIVALS and np.any(depth != width))
                or (p in RIVALS and depth.min() < 8)
            ):
                raise ArithmeticError("Invalid reference charges")
    return key, m


def mismatch(b, name, reference, x, y):
    if x.shape != y.shape or x.shape[1] != 8:
        raise ArithmeticError("Missing address")
    same = np.any(x != y, axis=1)
    sets = np.any(np.sort(x, axis=1) != np.sort(y, axis=1), axis=1)
    return dict(
        book=b, name=name, reference=reference, n=len(x), changed=same.sum(), sets=sets.sum()
    )


def control(b, r, current):
    rows = []
    fn = BEFORE / "calls" / f"test-{b}.npz"
    if int(r["book"]) != b or digest(fn) != r["sha256"]:
        raise ArithmeticError("Changed earlier reference")
    with np.load(fn, allow_pickle=False) as t:
        for j, k in enumerate(t["names"]):
            if k in current:
                rows.append(mismatch(b, k, "earlier", current[k], t["keys"][:, j]))
    with np.load(file(b), allow_pickle=False) as past:
        for k, label in [
            ("pairs_512", "baseline"),
            (STATIC.name, "refit"),
            (LOCAL.name, "faces_local"),
            *((key, key) for key in LAYERS),
        ]:
            y = past[label]
            ids = past["ids"]
            old = np.take_along_axis(ids, np.lexsort((ids, -y), axis=1)[:, :8], axis=1)
            rows.append(mismatch(b, k, "batched", current[k], old))
    for name, old in ((STATIC.name, SIMPLE), (LOCAL.name, REPLICATE)):
        rows.append(mismatch(b, name, "same_request", current[name], current[old]))
    return rows


def work(labels, data, keep):
    idx, sizes = indices(labels, keep)
    return work_means(data[idx], sizes)


def summaries(labels, score, hops, times, menu):
    rows = []
    for group, mask in (("all", labels >= 0), ("four", hops == 4), ("drop37", labels != 37)):
        values = work(labels, score, mask)
        for j, name in enumerate(menu):
            subset = score[mask, j]
            duration = times[mask, :, j].ravel()
            rows.append(
                dict(
                    name=name,
                    subset=group,
                    n=len(subset),
                    works=len(values),
                    hits=int(subset[:, 0].sum()),
                    answers=int(subset[:, 1].sum()),
                    **dict(zip(FIELDS, values[:, j].mean(0), strict=True)),
                    request_time=duration.mean(),
                    p50=np.median(duration),
                    p95=np.quantile(duration, 0.95),
                    minimum=int(subset[:, 8].min()),
                    maximum=int(subset[:, 8].max()),
                    skipped=int(np.sum(subset[:, 8] == 0)),
                )
            )
    return rows


def compare(menu, primary, values, n=DRAWS):
    names = list(menu)
    if values.shape != (19, len(names), len(FIELDS)) or not np.isfinite(values).all():
        raise ValueError("Invalid work averages")
    draws = resamples(np.random.default_rng(SEED), "title", [1] * 19, n)
    chosen = np.vstack((np.full(19, 1 / 19), draws))
    result = (chosen @ values.reshape((19, -1))).reshape(n + 1, *values.shape[1:])
    pairs = [
        *((p.name, v.name) for p in (primary, ANCHOR, STATIC) for v in (FULL, DIRECT)),
        *((primary.name, k) for k in (ANCHOR.name, STATIC.name, LOCAL.name, TEACHER)),
    ]
    rows = []
    for a, b in pairs:
        for f in ("hit", "complete", "seconds"):
            x, y = [result[:, names.index(label), FIELDS.index(f)] for label in (a, b)]
            change = y / x if f == "seconds" else x - y
            lo, hi, left, right = np.quantile(
                change[1:], [0.025, 0.975, 0.025 / 30, 1 - 0.025 / 30]
            )
            rows.append(
                dict(
                    name=a,
                    other=b,
                    metric=f,
                    estimate=change[0],
                    low=lo,
                    high=hi,
                    lower=left,
                    upper=right,
                    draws=n,
                    seed=SEED,
                )
            )
    return rows, envelope(menu, primary.name, result)


def envelope(menu, primary, result):
    names = list(menu)
    a = names.index(primary)
    all_fixed = [i for i, p in enumerate(menu.values()) if p not in (*VARIABLE, *RIVALS)]
    leading = [i for i, p in enumerate(menu.values()) if p in LEAD]
    rows = []
    for label, ix in (("direct", all_fixed), ("leading", leading)):
        for f in ("seconds", "depth", "positions"):
            for quality in ("hit", "complete"):
                bill, grade = (result[..., FIELDS.index(k)] for k in (f, quality))
                # A draw may be cheaper than every fixed alternative. Such a point is
                # outside this envelope; do not extend a line or add a free policy.
                enough = bill[:, a] >= bill[:, ix].min(axis=1)
                if not enough.any():
                    raise ArithmeticError("Unavailable matched comparison")
                front = upper(bill[enough][:, ix], grade[enough][:, ix], bill[enough, a, None])
                change = grade[enough, a] - front.value[:, 0]
                r = int(enough[0])
                left, right = np.quantile(change[r:], [0.025, 0.975])
                rows.append(
                    dict(
                        menu=label,
                        bill=f,
                        quality=quality,
                        name=primary,
                        budget=bill[0, a],
                        observed=grade[0, a],
                        matched=front.value[0, 0] if r else "",
                        effect=change[0] if r else "",
                        low=left,
                        high=right,
                        feasible=int(enough.sum()) - r,
                        left=names[ix[front.left[0, 0]]] if r else "",
                        right=names[ix[front.right[0, 0]]] if r else "",
                        share=front.weight[0, 0] if r else "",
                    )
                )
    return rows


def main():
    for k in (
        "RIVER-TEST",
        "RIVER-GRADE",
        "RIVER-PILOT",
        "ROLES-TEST",
        "RAPID-TEST",
        "RAPID-RESULTS",
    ):
        verify(k + ".sha256")
    sigma, menu, primary = competitors()
    cases, laws, changes = [], {}, []
    for b, r, v, p in zip(
        titles("test"),
        read("river_test_calls"),
        read("rapid_test_calls"),
        read("role_test_records"),
        strict=True,
    ):
        x = full(b)
        key, m = audit(b, menu, r, x)
        cases.append((b, key, m))
        laws[b] = inputs(b, p)
        changes.extend(control(b, v, dict(zip(menu, key.transpose(1, 0, 2), strict=True))))
    if sum(len(k) for _, k, _ in cases) != TOTAL["test"][0]:
        raise ArithmeticError("Incomplete panel")
    write("river_test_parity", changes)
    write("river_test_law", check_law(laws, sigma))
    labs, moves, scores, times = [], [], [], []
    for b, key, clock in cases:
        e = Evidence(full(b), gold(b))
        labs.append(np.full(len(key), b))
        moves.append(e.hops)
        answers = []
        for j in range(len(menu)):
            a = complete(key[:, j, :3], e)[:, 1]
            c = complete(key[:, j], e)
            answers.append(np.column_stack((a, c[:, 0], c[:, 2])))
        timing = clock[..., :9].mean(axis=0)
        timing[..., :5] *= 1e-9
        scores.append(np.concatenate((np.stack(answers, axis=1), timing), axis=-1))
        times.append(clock[..., 0].transpose(1, 0, 2) * 1e-9)
    labels, hops, score, d = (np.concatenate(items) for items in (labs, moves, scores, times))
    rows = summaries(labels, score, hops, d, menu)
    write("river_test_quality", rows)
    primary_i = list(menu).index(primary.name)
    diffs = []
    for j, name in enumerate(menu):
        for i, outcome in enumerate(("hit", "complete")):
            counts = Counter(score[:, primary_i, i] - score[:, j, i])
            diffs.append(
                dict(
                    primary=primary.name,
                    name=name,
                    outcome=outcome,
                    gained=counts[1],
                    lost=counts[-1],
                    same=counts[0],
                )
            )
    write("river_test_switches", diffs)
    paired, matched = compare(menu, primary, work(labels, score, labels >= 0))
    write("river_test_paired", paired)
    write("river_test_mixtures", matched)
    for r in rows:
        if r["subset"] == "all":
            print(
                r["name"],
                r["answers"],
                round(100 * r["hit"], 3),
                round(100 * r["complete"], 3),
                round(1000 * r["seconds"], 4),
            )


if __name__ == "__main__":
    main()
