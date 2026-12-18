"""Ratios of title-resampled totals. Reselect each comparison on every paired draw."""

import numpy as np

from .caraway_stats import DRAWS, SEED, aggregate, ci, cluster_boot, group_ids, ordered
from .guten import WIDTHS, check
from .lupine_grade import DIRECT, GRADE, HEAD, HISTORICAL, RAW
from .lupine_stats import ABOUT, NAMES, f1, paired, unpack
from .oregano_answer import COLUMNS, INDEX, RULES, TAGS
from .oregano_answer import DIRECT as REF
from .tarragon_stats import PANELS

ISSUES = tuple(t + "_" + u + "_" + w for t in TAGS for u in COLUMNS for w in ("pure", "fallback"))
ANS = NAMES + ISSUES
POINTERS = ABOUT + TAGS
MAIN = len(NAMES) + 4 * INDEX
CHOICE = len(ABOUT) + INDEX
ADDED = len(HEAD) + len(POINTERS) * len(RAW)
FIELDS = ("compatible", "list_compatible")


def pack(part, past, earlier, raw, answers, count):
    n = len(past["groups"])
    check(raw.shape == (n, len(TAGS), len(RAW)) and answers.shape == (n, len(ISSUES), len(GRADE)))
    check(
        (raw[:, :, 1] <= past["head"][:, 4, None]).all() and (raw[:, :, 2:] <= raw[:, :, :1]).all()
    )
    check(
        count.shape == (n, len(TAGS), 2)
        and (count[:, :, 0] >= raw[:, :, 0]).all()
        and (count[:, :, 1] >= raw[:, :, 1]).all()
    )
    check(
        (answers[:, :, 1:] <= answers[:, :, :-1]).all()
        and (answers[:, :, 1] <= past["head"][:, 2, None]).all()
    )
    all_rows = np.column_stack([raw.reshape(n, -1), answers.reshape(n, -1), count.reshape(n, -1)])
    out = dict(answers=np.array(ANS), pointers=np.array(POINTERS))
    flags = past["flags"]
    for k, j in zip(PANELS[part], (np.ones(n, bool), flags, ~flags), strict=False):
        g = group_ids(past["groups"][j])
        previous = aggregate(g, earlier[j])
        fresh = aggregate(g, all_rows[j])
        check((fresh >= 0).all() and (fresh <= previous[:, 0, None]).all() and fresh.max() < 32768)
        h, p, q = unpack(previous)
        a = len(TAGS) * len(RAW)
        v = np.column_stack(
            [h, p.reshape(len(h), -1), fresh[:, :a], q.reshape(len(h), -1), fresh[:, a:]]
        )
        out[k] = ordered(v.astype("i2"))
    return out


def split(v):
    n = len(v)
    tail = ADDED + len(ANS) * len(GRADE)
    return (
        v[:, : len(HEAD)],
        v[:, len(HEAD) : ADDED].reshape(n, len(POINTERS), len(RAW)),
        v[:, ADDED:tail].reshape(n, len(ANS), len(GRADE)),
        v[:, tail:].reshape(n, len(TAGS), 2),
    )


def comparison(answer):
    offset = len(NAMES) if answer else len(ABOUT)
    scale = 4 if answer else 1
    me = MAIN if answer else CHOICE
    earlier = np.flatnonzero(DIRECT).tolist()
    old = list(range(len(HISTORICAL), offset))
    other = list(range(offset, offset + len(RULES) * scale))
    groups = dict(
        matched=[offset + scale * REF],
        prior_direct=earlier,
        all_prior=list(range(offset)),
        earlier_learned=old,
        direct_arm=other,
        combined=earlier + old + other,
    )
    if answer:
        groups["matched_scores"] = list(range(offset + scale * REF, offset + scale * (REF + 1)))
    groups["all_rivals"] = [i for i in range(len(ANS) if answer else len(POINTERS)) if i != me]
    return {"primary": me}, groups


def summary(part, data):
    h, p, q, t = split(data)
    common = dict(part=part, titles=len(h), **dict(zip(HEAD, map(int, h.sum(0)), strict=True)))
    a = [
        dict(
            **common,
            method=tag,
            **dict(zip(RAW, map(int, z), strict=True)),
            **dict(zip(FIELDS, map(int, c), strict=True)),
        )
        for tag, z, c in zip(TAGS, p[:, len(ABOUT) :].sum(0), t.sum(0), strict=True)
    ]
    b = []
    for tag, (issued, good, multi) in zip(ISSUES, q[:, len(NAMES) :].sum(0), strict=True):
        b.append(
            dict(
                **common,
                method=tag,
                issued=int(issued),
                correct=int(good),
                multi_right=int(multi),
                f1=float(200.0 * good / max(1, issued + common["short"])),
                precision=float(100.0 * good / max(1, issued)),
                recall=float(100.0 * good / max(1, common["short"])),
            )
        )
    return a, b


def report(part, data, draws=DRAWS):
    h, p, q, _ = split(data)
    n = h[:, 0].astype(int)
    aa = np.column_stack([h[:, 2], q[:, :, :2].reshape(len(h), -1)])
    target, groups = comparison(True)
    out = paired(
        part,
        n,
        f1(aa.sum(0)),
        f1(cluster_boot(aa, n, draws=draws)),
        ANS,
        target,
        groups,
        "short_f1",
        draws,
    )
    target, groups = comparison(False)
    for i, tag in enumerate(RAW[:2]):
        a = p[:, :, i]
        out.extend(
            paired(
                part,
                n,
                100.0 * a.sum(0) / n.sum(),
                100.0 * cluster_boot(a, n, draws=draws),
                POINTERS,
                target,
                groups,
                tag,
                draws,
            )
        )
    widths = rows(part, n, list(POINTERS), draws, p[:, :, 2:], target, groups, "named")
    return out, widths


def rows(k, n, names, draws, x, target, groups, metric):
    pos = x.sum(0) * 100 / n.sum()
    matrix = x.reshape(len(x), -1)
    columns = {}
    selected = []
    ix = []
    for j, col in enumerate(matrix.T):
        t = col.tobytes()
        if t not in columns:
            columns[t] = len(columns)
            selected.append(j)
        ix.append(columns[t])
    ix = np.asarray(ix).reshape(len(names), 3)
    del columns
    trials = cluster_boot(matrix[:, selected], n, draws=draws)
    trials *= 100.0
    out = []
    for tag, group in groups.items():
        opt = np.asarray(group, "i")
        check(len(opt) > 0)
        leader = opt[pos[opt].argmax(0)]
        single = opt[pos[opt].mean(1).argmax()]
        env = np.zeros((draws, 3))
        best = np.zeros(draws)
        for i in range(0, len(opt), 32):
            z = trials[:, ix[opt[i : i + 32]]]
            env = np.maximum(env, z.max(1))
            best = np.maximum(best, z.mean(2).max(1))
        for design, h in target.items():
            check(h not in group)
            raw = trials[:, ix[h]]
            for j, label in enumerate((*map(str, WIDTHS), "mean", "fixed", "minimum")):
                if j < 3:
                    mine, rival, who = pos[h, j], pos[leader[j], j], names[leader[j]]
                    delta = raw[:, j] - env[:, j]
                elif j == 3:
                    mine, rival, who = pos[h].mean(), pos[opt].max(0).mean(), "per_width"
                    delta = (raw - env).mean(1)
                elif j == 4:
                    mine, rival, who = pos[h].mean(), pos[single].mean(), names[single]
                    delta = raw.mean(1) - best
                else:
                    least = int((pos[h] - pos[opt].max(0)).argmin())
                    mine, rival, who = (
                        pos[h, least],
                        pos[leader[least], least],
                        names[leader[least]],
                    )
                    delta = (raw - env).min(1)
                out.append(
                    dict(
                        part=k,
                        metric=metric,
                        design=design,
                        name=names[h],
                        width=label,
                        against=tag,
                        leader=who,
                        n=int(n.sum()),
                        titles=len(n),
                        controls=len(opt),
                        patterns=len(selected),
                        mine=mine,
                        rival=rival,
                        delta=mine - rival,
                        **ci(delta, 3),
                        seed=SEED,
                        draws=draws,
                    )
                )
    return out
