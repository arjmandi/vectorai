"""Earlier whole-page controls plus every new path, anonymous by normalized title."""

import numpy as np

from .caraway_stats import DRAWS, aggregate, group_ids, ordered
from .guten import WIDTHS, check
from .oregano_display import CONTROL, NAMES, PRIMARY, eligibility
from .oregano_stats import rows
from .oregano_zoom import COSTS, MEASURES
from .tarragon_stats import PANELS, SIZES

PAST = 2046
LOW = NAMES.index("structured_pinned_select_whole_limited_nested")
HEAD = ("n", "long", "short", "text_n")
METADATA = ("names", "direct", "matched", "limited")


def pack(part, past, measures, costs):
    n = SIZES[part][0]
    check(measures.shape == (n, len(MEASURES), len(NAMES), 3))
    check(costs.shape == (n, len(NAMES), 3, len(COSTS)))
    check((measures[:, 0] <= past["head"][:, 3, None, None]).all() and (costs >= 0).all())
    d, m, r = eligibility()
    out = dict(
        names=np.r_[past["names"], np.array(NAMES)],
        direct=np.r_[past["direct"], d],
        matched=np.r_[past["matched"], m],
        limited=np.r_[np.zeros(PAST, bool), r],
    )
    check(len(set(out["names"])) == PAST + len(NAMES))
    a = out["direct"]
    check(a[:PAST].sum() == 1306 and (a & out["matched"])[:PAST].sum() == 856)
    check(not a[PRIMARY + PAST] and a[CONTROL + PAST])
    mask = past["flags"]
    joined = np.column_stack(
        [past["head"], past["hits"].reshape(n, -1), measures.reshape(n, -1)]
    ).astype("i1")
    for k, j in zip(PANELS[part], (np.ones(n, bool), mask, ~mask), strict=False):
        merged = aggregate(group_ids(past["groups"][j]), joined[j])
        check((merged >= 0).all() and (merged <= merged[:, 0, None]).all() and merged.max() < 32768)
        out[k] = ordered(merged.astype("i2"))
        out[k + "_cost"] = costs[j].sum(0)
    return out


def restore(d, k):
    v = d[k]
    a = v[:, :4]
    cut = 4 + PAST * 3
    x = v[:, 4:cut].reshape(len(a), PAST, 3)
    y = v[:, cut:].reshape(len(a), len(MEASURES), len(NAMES), 3)
    check((a[:, 0] > 0).all() and (v >= 0).all() and (v <= a[:, 0, None]).all())
    check((x <= a[:, 3, None, None]).all() and (y[:, 0] <= a[:, 3, None, None]).all())
    check(
        (y[:, 1] <= a[:, 1, None, None]).all() and (y[:, 2] <= np.minimum(y[:, 0], y[:, 1])).all()
    )
    check((y[:, 5] <= np.minimum(y[:, 0], y[:, 4])).all() and (y[:, 4] <= y[:, 3]).all())
    check(d[k + "_cost"].shape == (len(NAMES), 3, len(COSTS)))
    check(tuple(d["names"][PAST:]) == NAMES)
    return a, x, y


def summary(d, k):
    a, _, y = restore(d, k)
    head = dict(zip(HEAD, map(int, a.sum(0)), strict=True))
    t = y.sum(0)
    out = []
    for i, name in enumerate(NAMES):
        for j, w in enumerate(WIDTHS):
            v = dict(zip(MEASURES, map(int, t[:, i, j]), strict=True))
            c = dict(zip(COSTS, map(int, d[k + "_cost"][i, j]), strict=True))
            check(c["words"] <= head["n"] * w)
            out.append(
                dict(
                    part=k,
                    titles=len(a),
                    name=name,
                    width=w,
                    **{h: int(d[h][i + PAST]) for h in METADATA[1:]},
                    **head,
                    **v,
                    **c,
                    coverage=100 * v["text"] / head["n"],
                    named_f1=200 * v["correct"] / max(1, v["delivered"] + head["short"]),
                )
            )
    return out


def paired(d, k, draws=DRAWS):
    a, x, y = restore(d, k)
    n = a[:, 0].astype(int)
    names = d["names"]
    direct = d["direct"].astype(bool)
    matched = d["matched"].astype(bool)
    limited = d["limited"].astype(bool)
    new = np.arange(len(names)) >= PAST
    groups = dict(
        direct=np.flatnonzero(direct),
        matched=np.flatnonzero(direct & matched),
        prior=np.flatnonzero(direct & ~new),
        prior_matched=np.flatnonzero(direct & matched & ~new),
        new_direct=np.flatnonzero(direct & new),
        independent=np.flatnonzero(direct & new & np.char.endswith(names, "_free")),
        equal=[PAST + CONTROL],
        single=[PAST + NAMES.index("structured_pinned_select_single_parent_nested")],
        upper=[PAST + NAMES.index("structured_pinned_select_upper_parent_nested")],
        unpinned=[PAST + NAMES.index("structured_unpinned_select_whole_parent_nested")],
        one=[PAST + NAMES.index("structured_one_select_whole_parent_nested")],
        cue=[PAST + NAMES.index("structured_cue_select_whole_parent_nested")],
        all_other=np.flatnonzero(np.arange(len(names)) != PAST + PRIMARY),
    )
    target = {"primary": PAST + PRIMARY}
    out = rows(k, n, names, draws, np.concatenate([x, y[:, 0]], 1), target, groups, "text")
    other = dict(
        direct=np.flatnonzero(direct[PAST:]),
        matched=np.flatnonzero((direct & matched)[PAST:]),
        equal=[CONTROL],
        all_other=np.flatnonzero(np.arange(len(NAMES)) != PRIMARY),
    )
    for j, key in enumerate(MEASURES[1:], 1):
        out += rows(k, n, NAMES, draws, y[:, j], {"primary": PRIMARY}, other, key)
    q = limited[PAST:]
    index = np.flatnonzero(q)
    rivals = dict(
        limited=np.flatnonzero(direct[PAST:][q]),
        limited_matched=np.flatnonzero((direct & matched)[PAST:][q]),
    )
    out += rows(
        k,
        n,
        np.array(NAMES)[q],
        draws,
        y[:, 0, q],
        {"rank": index.tolist().index(LOW)},
        rivals,
        "text",
    )
    return out
