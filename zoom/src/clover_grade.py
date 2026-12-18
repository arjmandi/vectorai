"""Answer, edit and trajectory outcomes. Every method sees the same denominators."""

from dataclasses import asdict

import numpy as np

from .clover import SIZES
from .guten import check
from .lilac import ANSWERS, structure
from .lilac_grade import METRICS, loose, normalized

TALLY = (
    "yes",
    "no",
    "unknown",
    "switch",
    "lost",
    "found",
    "ever_lost",
    "paraphrase_changes",
    "paraphrase_stable",
    "paraphrase_flips",
    "scope_changes",
    "scope_stable",
    "scope_flips",
    "affirmative_changes",
    "affirmative_stable",
    "affirmative_flips",
)
TRAJECTORY = ("through", "available_through", "quartets_through")


def code(t, fn):
    lookup = {fn(k): j for j, k in enumerate(ANSWERS)}
    check(len(lookup) == 3)
    return np.array([lookup.get(fn(v), -1) for v in t], "i")


def aggregate(raw, votes):
    n = len(raw)
    check(votes.ndim == 3 and votes.shape[:2] == (n, 4) and votes.min() >= 0 and votes.max() < 3)
    m = votes.shape[-1]
    truth = [r["label"] for r in raw]
    exact = code(truth, normalized)
    hits = votes == exact[:, None, None]
    relaxed = votes == code(truth, loose)[:, None, None]
    groups = structure(raw)
    pids = list(dict.fromkeys(k[0] for k in groups))
    numbering = {p: j for j, p in enumerate(pids)}
    address = np.asarray([numbering[t["PassageID"]] for t in raw], "i")
    bucket = np.asarray([numbering[k[0]] for k in groups], "i")
    count = len(pids)
    g = np.full((len(groups), 4), -1, "i")
    for j, b in enumerate(groups.values()):
        for slot, row in b.items():
            g[j, slot] = row
            check(bucket[j] == address[row])
    check(np.array_equal(np.sort(g[g >= 0]), np.arange(n)))
    full = (g >= 0).all(axis=1)
    whole = np.ones((len(g), 4, m), bool)
    for col in g.T:
        live = col >= 0
        whole[live] &= hits[col[live]]
    tally = {k: (votes == i).sum(0) for i, k in enumerate(TALLY[:3])}
    before = np.zeros_like(hits)
    before[:, 1:] = hits[:, :-1]
    # At width zero there is no preceding decision. Cumulative loss starts at 48.
    switch = np.zeros_like(hits)
    switch[:, 1:] = np.diff(votes, axis=1) != 0
    gained = hits & ~before
    gained[:, 0] = False
    lost = before & ~hits
    cumulative = np.zeros_like(hits)
    cumulative[:, 2:] = np.logical_or.accumulate(lost[:, 2:], axis=1)
    tally.update(
        switch=switch.sum(0), lost=lost.sum(0), found=gained.sum(0), ever_lost=cumulative.sum(0)
    )
    streams = [(address, hits), (address, relaxed), (bucket, whole), (bucket[full], whole[full])]
    for k, j in zip(METRICS[4:], (1, 2, 3), strict=True):
        ok = (g[:, 0] >= 0) & (g[:, j] >= 0)
        i, u = g[ok, 0], g[ok, j]
        streams.append((bucket[ok], hits[i] & hits[u]))
        changed = np.array(
            [normalized(truth[a]) != normalized(truth[b]) for a, b in zip(i, u, strict=True)]
        )
        stays = votes[i] == votes[u]
        tally[k + "_changes"] = np.full((4, m), int(changed.sum()))
        tally[k + "_stable"] = stays[changed].sum(0)
        tally[k + "_flips"] = (~stays[~changed]).sum(0)
    check(tuple(tally) == TALLY)
    limit = np.zeros((count, len(METRICS)), "i")
    price = np.zeros((count, 4, m, len(METRICS)), "i")
    total = np.zeros((count, m, 3), "i")
    for col, (ids, correct) in enumerate(streams):
        limit[:, col] = np.bincount(ids, minlength=count)
        np.add.at(price[..., col], ids, correct)
        if col in (0, 2, 3):
            np.add.at(total[..., (0, 2, 3).index(col)], ids, correct[:, 1:].all(axis=1))
    check(limit.max() <= 65535)
    result = dict(
        count=limit.astype("u2"),
        values=price.astype("u2"),
        all_three=total.astype("u2"),
        moves=np.stack(list(tally.values()), axis=-1).astype("i"),
        open=np.array((exact < 0).sum()),
    )
    verify(result)
    return result


def verify(report):
    count = report["count"].astype("i8")
    n, r = count.shape
    v = report["values"]
    m = v.shape[2]
    all_three = report["all_three"]
    changes = report["moves"]
    check(v.shape == (n, 4, m, len(METRICS)) and r == len(METRICS))
    check((count >= 0).all() and (count.sum(0) > 0).all())
    check(count[:, 0].sum() > 0 and np.array_equal(count[:, 0], count[:, 1]))
    check((v >= 0).all() and (v <= count[:, None, None, :]).all())
    check(
        all_three.shape == (n, m, 3) and np.all(all_three <= v[:, 1:, :][:, :, :, [0, 2, 3]].min(1))
    )
    check(changes.shape == (4, m, len(TALLY)) and (changes >= 0).all())
    check(
        int(report["open"]) >= 0
        and np.all(v[:, :, :, 0].sum(0) + int(report["open"]) <= count[:, 0].sum())
    )
    check(np.all(changes[:, :, :3].sum(-1) == count[:, 0].sum()))
    check(
        np.array_equal(
            np.diff(v[:, :, :, 0].sum(0, dtype="i8"), axis=0), changes[1:, :, 5] - changes[1:, :, 4]
        )
    )
    check((changes[:, :, 4] + changes[:, :, 5] <= changes[:, :, 3]).all())
    check(np.all(changes[0, :, 3:7] == 0) and np.all(changes[1, :, 6] == 0))


def rates(report):
    n = report["count"].sum(axis=0).astype("d")
    value = report["values"].sum(axis=0)
    return 100 * value / n[None, None, :]


def summaries(policies, report, part):
    verify(report)
    n = report["count"].sum(axis=0)
    v = report["values"].sum(axis=0)
    means = rates(report)
    check(v.shape[1] == len(policies))
    joints = report["all_three"].sum(0)
    out = []
    for j, p in enumerate(policies):
        for i, k in enumerate(SIZES):
            counts = {s: int(v[i, j, col]) for col, s in enumerate(METRICS)}
            out.append(
                dict(
                    part=part,
                    **asdict(p),
                    width=k,
                    passages=len(report["count"]),
                    uncovered=int(report["open"]),
                    **{s + "_n": int(n[col]) for col, s in enumerate(METRICS)},
                    **counts,
                    **{s + "_pct": float(means[i, j, col]) for col, s in enumerate(METRICS)},
                    **{s: int(z) for s, z in zip(TALLY, report["moves"][i, j], strict=True)},
                    **{s: int(z) for s, z in zip(TRAJECTORY, joints[j], strict=True)},
                )
            )
    return out
