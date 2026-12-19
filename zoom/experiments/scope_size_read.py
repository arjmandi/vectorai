"""Read the same prompts across collection sizes. No correct answer strings are loaded."""

import json
import sys
import time

import numpy as np

from src.scope_pair import (
    HOME,
    PASSAGES,
    QUESTIONS,
    ROOT,
    TIMES,
    check,
    emit,
    encoded,
    lock,
    read,
    save,
    sha,
    stamp,
)
from src.scope_size import (
    SIZES,
    alone,
    cosine,
    cosine_check,
    growing,
    literal,
    menus,
    positions,
    prompt_means,
    sizes,
)

from .scope_pair_read import accept, code, owner

PINS = (
    "SCOPE-SWAP-PLAN",
    "SCOPE-SIZE-PLAN",
    "SCOPE-SIZE-CODE",
    "SCOPE-PAIR-OBSERVED",
    "SCOPE-PAIR-ENCODED",
    "SCOPE-PAIR-TEXTS",
)
TEMP = HOME / "size"


def commitments():
    return stamp(
        {r: np.frombuffer((ROOT / (r + ".sha256")).read_bytes(), dtype=np.uint8) for r in PINS}
    )


def build():
    q = encoded("queries")
    docs = [encoded(s) for s in ("a", "b")]
    ptr = [d["ptr"] for d in docs]
    order = menus()
    length = sizes(ptr, order)
    own = owner()
    check(len(own) == QUESTIONS and np.unique(own).size == 664)
    return q, docs, ptr, order, length, own


def gap(a, b):
    check(a.shape == b.shape)
    error = float(np.max(abs(a - b)))
    check(error < 1e-8, error)
    return error


def combine(s):
    """Assemble A,B,A',B' from the three SCOPE-PAIR contrasts."""
    for i, j, c, r in ((0, 0, 2, 0), (0, 1, 3, 1)):
        gap(s[i, :, j], s[c, :, r])
    return np.stack((s[0, :, 0], s[0, :, 1], s[2, :, 1], s[3, :, 0]), axis=1)


def compute(ctx, head):
    q, docs, ptr, order, length, own = ctx
    rows = positions(q["ptr"], own)
    section = slice(32 * head, 32 * (head + 1))
    vec = np.ascontiguousarray(q["q"][:, section], dtype=float)
    k = [np.ascontiguousarray(d["k"][:, section], dtype=float) for d in docs]
    started = time.perf_counter()
    z = growing(vec, k, ptr, rows, order, length)
    first = time.perf_counter()
    single = alone(vec, k, ptr, rows)
    second = time.perf_counter()
    single_error = gap(z[0, :, :2], single)
    gap(z[0, :, 2:], single[:, ::-1])
    indices = np.unique(
        np.r_[0, 1, np.linspace(0, len(vec) - 1, 9).round().astype(int), q["ptr"][4] - 1]
    )
    literal_error = literal(vec, k, ptr, rows, order, z, indices)
    levels = prompt_means(z, q["ptr"])
    only = prompt_means(single, q["ptr"])
    check(levels.shape == (len(SIZES), len(TIMES), 4, QUESTIONS, 4))
    del z
    obs, _ = accept(head, code())
    orig = combine(obs["forecasts"])
    again = combine(obs["forecasts"] + obs["differences"])
    report = dict(
        single_error=single_error,
        book_error=gap(orig, levels[-1]),
        replica_error=gap(again, levels[-1]),
        literal_error=literal_error,
        literal_rows=len(indices),
        comparisons=int(len(vec) * sum(len(v) for v in k)),
        source=int(sum(np.diff(p)[rows].sum() for p in ptr)),
        all_s=first - started,
        single_s=second - first,
        check_s=time.perf_counter() - second,
    )
    return dict(levels=levels, only=only), report


def similarities(ctx):
    q, docs, ptr, order, length, own = ctx
    query = q["hidden"]
    hidden = [d["hidden"] for d in docs]
    start = time.perf_counter()
    front = cosine(query, hidden, ptr, own, order, length)
    mid = time.perf_counter()
    replay = cosine_check(query, hidden, ptr, own, order)
    end = time.perf_counter()
    for d in docs:
        gap(d["centroid"], np.average(d["hidden"], axis=0, weights=np.diff(d["ptr"])))
    p = HOME / "similarity.npz"
    check(sha(p) == read("similarity")[0]["sha"])
    with np.load(p, allow_pickle=False) as z:
        a, b = z["first"], z["second"]
    check(front.shape == replay.shape == (2, len(SIZES), 4, QUESTIONS, 4))
    report = dict(
        single_error=gap(front[:, 0], replay[:, 0]),
        book_error=gap(front[:, -1, :2], a),
        replica_error=gap(replay[:, -1, :2], b),
        literal_error=gap(front, replay),
        literal_rows=len(query),
        comparisons=2 * len(query) * PASSAGES,
        source=2 * len(query),
        all_s=mid - start,
        single_s=0.0,
        check_s=end - mid,
    )
    return dict(front=front, replay=replay), report


def paths(idx):
    p = TEMP / f"read-{idx:02d}"
    return p.with_suffix(".npz"), p.with_suffix(".json")


def load(idx, tag):
    a, p = paths(idx)
    r = json.loads(p.read_bytes())
    check(r["head"] == idx and r["code"] == tag and r["sha"] == sha(a))
    with np.load(a, allow_pickle=False) as x:
        v = dict(x)
    check(r["digest"] == stamp(v))
    check(all(np.isfinite(x).all() for x in v.values()))
    check(
        max(r[k] for k in ("book_error", "single_error", "replica_error", "literal_error")) < 1e-8
    )
    return v, r


def ungraded(levels):
    tag = commitments()
    ledger = read("size_reads")
    check(len(ledger) == 13)
    y = None
    for head in range(12):
        data, meta = load(head, tag)
        check({k: str(v) for k, v in meta.items()} == ledger[head])
        a = data["levels"]
        both = np.stack([a[0], a[-1]])
        obs, _ = accept(head, code())
        first = combine(obs["forecasts"])
        other = combine(obs["forecasts"] + obs["differences"])
        gap(first, both[-1])
        gap(other, both[-1])
        # Preserve the first 700-passage calculation and its switched counterpart.
        row = np.stack([a.copy(), a.copy()])
        row[0, -1] = first
        row[1, 0, :, :2] = data["only"]
        row[1, 0, :, 2:] = data["only"][:, ::-1]
        y = row if y is None else y + row
    y /= 12.0
    base, meta = load(12, tag)
    check({k: str(v) for k, v in meta.items()} == ledger[12])
    first, second = base["front"].copy(), base["replay"]
    p = HOME / "similarity.npz"
    check(sha(p) == read("similarity")[0]["sha"])
    with np.load(p, allow_pickle=False) as z:
        first[:, -1, :2] = z["first"]
    gap(first, second)
    sim = np.stack((first, second))
    y = np.swapaxes(y, 1, 2)[:, None]
    sim = np.repeat(sim[:, :, None], len(TIMES), axis=2)
    all_scores = np.concatenate([y, sim], axis=1)
    check(all_scores.shape == (2, 3, len(TIMES), len(levels), 4, QUESTIONS, 4))
    gap(all_scores[0], all_scores[1])
    return all_scores


def run(act):
    check(act in ("export", "verify", "pilot"))
    lock(*PINS)
    ctx = build()
    q, docs, ptr, perm, counts, own = ctx
    if act == "pilot":
        print(perm.shape, counts.shape, len(own), stamp(dict(order=perm)), flush=True)
        return
    TEMP.mkdir(exist_ok=True)
    tag = commitments()
    rows = []
    for h in range(13):
        dst, record = paths(h)
        if act == "export" and not record.exists():
            data, stats = similarities(ctx) if h == 12 else compute(ctx, h)
            save(dst, data, act)
            r = dict(head=h, code=tag, digest=stamp(data), sha=sha(dst), **stats)
            with record.open("x") as f:
                json.dump(r, f, sort_keys=True, allow_nan=False)
        _, info = load(h, tag)
        rows.append(info)
        print(
            act,
            h,
            round(info["all_s"], 3),
            round(info["check_s"], 3),
            info["digest"][:12],
            flush=True,
        )
    emit("size_reads", rows, act)
    stamp_order = stamp(dict(permutation=perm))
    values = []
    for j, k in enumerate(SIZES):
        for i, world in enumerate(("a", "b", "a_flip", "b_flip")):
            lengths = counts[i, own, j]
            values.append(
                dict(
                    size=k,
                    side=world,
                    n=len(lengths),
                    minimum=int(lengths.min()),
                    maximum=int(lengths.max()),
                    average=lengths.mean(),
                    positions=int(lengths.sum()),
                    order=stamp_order,
                )
            )
    emit("size_counts", values, act)
    all_scores = ungraded(SIZES)
    emit(
        "size_passes",
        [
            dict(
                first=stamp(dict(vals=all_scores[0])),
                second=stamp(dict(vals=all_scores[1])),
                maximum=gap(all_scores[0], all_scores[1]),
            )
        ],
        act,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
