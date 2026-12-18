"""Grade only sealed intervals and a separate, unattainable single-reference ceiling."""

from collections import Counter
from itertools import chain

import numpy as np

from .dill import MAX, TAGS
from .guten import check

METRICS = ("f1", "novel", "em", "hit", "raw_words", "len", "absent", "answer_cue", "new_words")
EXTRA = ("same_focus", "kept_focus", "kept_screen", "held_f1", "held_novel")
CEILING = (
    "cue_raw",
    "cue_novel",
    "sentence_raw",
    "sentence_novel",
    "screen_f1",
    "screen_novel",
    "hit",
)
VIEWS = ("words", "pieces", "hit", "local_cost", "identical")
MODES = (*TAGS, "all_pieces")


def reply(tokens, q, ref, count, hits, cue):
    bag = Counter(tokens)
    target = Counter(ref)
    full = bag & target
    fresh = sum(v for k, v in full.items() if k not in q)
    m = sum(v for k, v in bag.items() if k not in q)
    n = sum(v for k, v in target.items() if k not in q)
    return (
        2 * full.total() / max(1, len(tokens) + len(ref)),
        2 * fresh / max(1, m + n),
        int(bool(tokens) and tokens == ref),
        int(hits),
        count,
        len(tokens),
        int(count == 0),
        int(cue),
        m,
    )


def one(src, case, question, ref, spans, selected, indices):
    n = len(selected)
    q = set(question)
    views = list(chain.from_iterable(case.graph.levels))
    src.confirm(case, selected)
    check(len(views) == n)
    xyz, score = src.solve(case, question, [ref], np.ones((n, 1, 6)))
    src.confirm(case, xyz)

    def inside(a, b):
        return any(a <= s < t <= b for s, t, _ in spans)

    def measure(a, b):
        t = list(chain.from_iterable(src.words[a:b]))
        return reply(t, q, ref, b - a, inside(a, b), src.guard.cue[a:b].any())

    # Grade unique coordinates once. Preserve all policy multiplicities afterwards.
    parts = selected.reshape(-1, 2).astype("i8")
    radix = len(src.words) + 1
    ids, inv = np.unique(parts[:, 0] * radix + parts[:, 1], return_inverse=True)
    stats = np.asarray([measure(*divmod(int(k), radix)) for k in ids])
    values = stats[inv].reshape(n, len(TAGS), -1)
    ceiling = score[:, [MAX - 2, MAX - 1, 2 * MAX - 2, 2 * MAX - 1]]
    for h in range(2):
        peak = values[:, h * MAX : (h + 1) * MAX, :2].max(1)
        check((ceiling[:, h * 2 : h * 2 + 2] >= peak - 1e-10).all())
    # Check the four maximizing oracle spans directly on the first display.
    for j, k in enumerate([MAX - 2, MAX - 1, 2 * MAX - 2, 2 * MAX - 1]):
        check(abs(measure(*xyz[0, k])[j % 2] - ceiling[0, j]) < 1e-10)
    all_text = []
    for view in views:
        words = [w for a, b in view for w in src.words[a:b]]
        t = list(chain.from_iterable(words))
        all_text.append(
            reply(
                t,
                q,
                ref,
                len(words),
                any(inside(a, b) for a, b in view),
                any(src.guard.cue[a:b].any() for a, b in view),
            )
        )
    raw = np.array(all_text)
    data = np.concatenate([values, raw[:, None, :]], axis=1)
    check((data[..., 3] <= raw[:, None, 3]).all())
    oracle = np.column_stack([ceiling, raw[:, [0, 1, 3]]])
    upper = np.stack([a.max(0) for a in np.split(oracle, np.cumsum(case.graph.widths)[:2])])
    prev = selected[indices[:, 0]]
    first = values[indices[:, 0]]
    seen = prev[..., 1] > prev[..., 0]
    active = indices.copy()
    extra = []
    a, b = prev.transpose(2, 0, 1)
    # A focus is kept if its entire earlier interval is still visible, even
    # when the new highlighted interval moves. Count empty initial states separately.
    for h in range(1, 3):
        now = indices[:, h]
        same = (prev == selected[now]).all(-1) & seen
        retained = np.zeros_like(seen)
        full = np.zeros(len(now), bool)
        for k in np.unique(now):
            rows = np.flatnonzero(k == now)
            for u, v in views[k]:
                retained[rows] |= (u <= a[rows]) & (b[rows] <= v) & seen[rows]
            for t in np.unique(active[rows, 0]):
                full[rows[active[rows, 0] == t]] = all(
                    any(u <= x < y <= v for u, v in views[k]) for x, y in views[t]
                )
        check((~same | retained).all() and (retained | ~seen | ~full[:, None]).all())
        extra.append(
            np.stack(
                [
                    same,
                    retained,
                    np.broadcast_to(full[:, None], same.shape),
                    first[..., 0] * retained,
                    first[..., 1] * retained,
                ],
                axis=-1,
            )
        )
    return data, oracle, upper, np.stack(extra, axis=1)


def verify(t):
    x = t["summary"]
    o = t["bound"]
    a = t["scores"]
    sums = t["totals"]
    check(x.shape == (226, 3, 73, len(METRICS)) and o.shape == (60, 226, 3, len(CEILING)))
    check(sums.shape == (60, 226, 3, len(VIEWS)) and t["change"].shape == (226, 2, 72, len(EXTRA)))
    check(
        a.shape == (60, 226, 3, 73, 2)
        and np.isfinite(a).all()
        and (a >= 0).all()
        and (a <= 30 + 1e-9).all()
    )
    check(np.allclose(x[..., :2], a.sum(0), rtol=0, atol=1e-9))
    check((x[..., :-1, 4] <= 48 * 1800).all() and (x[:, :, -1, 4] == sums[..., 0].sum(0)).all())
    check((x[..., 3] <= x[:, :, -1:, 3]).all() and (o[..., 6] == sums[..., 2]).all())
    check((t["union"][:, None] >= o - 1e-9).all() and (o[..., :2] >= o[..., 2:4] - 1e-9).all())
    check(
        (a[..., : 2 * MAX, :] <= o[..., None, :2] + 1e-9).all()
        and (a[..., MAX : 2 * MAX, :] <= o[..., None, 2:4] + 1e-9).all()
    )
    check(np.allclose(a[..., -1, :], o[..., 4:6]))
    check(t["modes"].tolist() == list(MODES) and t["metrics"].tolist() == list(METRICS))
    check(t["variables"].tolist() == list(VIEWS) and t["columns"].tolist() == list(CEILING))
    check(t["extras"].tolist() == list(EXTRA))
    nested = t["ordered"]
    check(nested.sum() == 182 and (t["change"][nested, :, :, 2] == 1800).all())
    check((t["change"][nested, :, :, 1] == 1800 - x[nested, 0:1, :-1, 6]).all())
    check((t["change"][..., 0] <= t["change"][..., 1]).all())
    check(len(set(t["names"])) == 226)
