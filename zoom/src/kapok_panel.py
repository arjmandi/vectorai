"""Title-paired inference with every earlier answer, list intervention and direct scorer."""

import numpy as np

from .caraway_stats import DRAWS, aggregate, cluster_boot, group_ids, ordered
from .guten import check
from .jute_stats import NAMES as BEFORE
from .kapok_decide import COLUMNS, METHODS, L
from .kapok_learn import CONTROL, FAMILIES, SPECS
from .kapok_response import MAIN
from .lupine_grade import GRADE, HEAD, RAW
from .lupine_stats import f1, paired
from .oregano_stats import ANS as PRIOR
from .oregano_stats import rows
from .tarragon_stats import PANELS

ADD = tuple("kapok_" + m for m in METHODS)
POINTERS = BEFORE + ADD
EXTRA = tuple(k + "_" + c + "_" + v for k in ADD for c in COLUMNS for v in ("pure", "fallback"))
ANS = PRIOR + EXTRA
WIDTH = len(HEAD) + len(POINTERS) * len(RAW)
SCALE = len(COLUMNS) * 2
CHECKPOINT = len(BEFORE)


def pack(part, past, previous, answers, fresh, issued, winners):
    n = len(past["groups"])
    check(len(set(POINTERS)) == len(POINTERS) and len(set(ANS)) == len(ANS))
    all_p = np.concatenate([previous, fresh], axis=1)
    all_a = np.concatenate([answers, issued], axis=1)
    check(all_p.shape == (n, len(POINTERS), len(RAW)) and all_a.shape == (n, len(ANS), len(GRADE)))
    y = np.column_stack([past["head"], all_p.reshape(n, -1), all_a.reshape(n, -1)])
    check((y >= 0).all() and (y <= 1).all() and tuple(SPECS[i][0] for i in winners) == FAMILIES)
    d = dict(
        pointers=np.asarray(POINTERS), answers=np.asarray(ANS), choices=np.asarray(winners, "i")
    )
    flags = past["flags"]
    for k, j in zip(PANELS[part], (np.ones(n, bool), flags, ~flags), strict=False):
        q = aggregate(group_ids(past["groups"][j]), y[j])
        check(q.max() < 32768)
        d[k] = ordered(q.astype("i2"))
    return d


def unpack(v):
    h = v[:, : len(HEAD)]
    p = v[:, len(HEAD) : WIDTH].reshape(len(h), len(POINTERS), len(RAW))
    y = v[:, WIDTH:].reshape(len(h), len(ANS), len(GRADE))
    check((v >= 0).all() and (v <= h[:, :1]).all() and (h[:, 0] > 0).all())
    check(
        (p[:, :, 1:] <= p[:, :, :1]).all()
        and (p[:, :, 1] <= h[:, 4, None]).all()
        and (p[:, :, 0] <= h[:, 3, None]).all()
    )
    check((p[:, :, 2:-1] <= p[:, :, 3:]).all() and (y[:, :, 1:] <= y[:, :, :-1]).all())
    check((y[:, :, 1] <= h[:, 2, None]).all() and (y[:, :, 2] <= h[:, 4, None]).all())
    return h, p, y


def rivals(winners, answer):
    check(tuple(SPECS[i][0] for i in winners) == FAMILIES)
    old = len(PRIOR if answer else BEFORE)
    scale = SCALE if answer else 1
    me = winners[FAMILIES.index(MAIN)]
    target = old + scale * me

    def ix(j):
        return old + scale * j

    def expand(cases):
        return [ix(i) + k for i in cases for k in range(scale)]

    direct = [i for i, (f, _, _) in enumerate(SPECS) if f in CONTROL]
    raw = list(range(L, len(METHODS)))
    spatial = [i for i, (f, _, _) in enumerate(SPECS) if f in ("screens", "coarse")]
    sub = dict(
        prior=list(range(old)),
        raw=expand(raw),
        learned_direct=expand(direct),
        direct=[*range(old), *expand(raw + direct)],
        spatial_ablation=expand(spatial),
        all_rivals=[i for i in range(old + scale * len(METHODS)) if i != target],
    )
    _, init, trees = SPECS[me]
    for j, f in enumerate(FAMILIES):
        if f == MAIN:
            continue
        sub["chosen_" + f] = [ix(winners[j])]
        sub["matched_" + f] = [ix(SPECS.index((f, init, trees)))]
    return dict(primary=target), sub


def summary(part, d):
    head, x, a = unpack(d)
    common = dict(
        part=part, titles=len(head), **dict(zip(HEAD, map(int, head.sum(0)), strict=True))
    )
    choices = [
        dict(**common, method=t, **dict(zip(RAW, map(int, z), strict=True)))
        for t, z in zip(POINTERS, x.sum(0), strict=True)
    ]
    ans = []
    for name, (m, r, k) in zip(ANS, a.sum(0), strict=True):
        ans.append(
            dict(
                **common,
                method=name,
                issued=int(m),
                correct=int(r),
                multi_right=int(k),
                f1=float(200 * r / max(1, m + common["short"])),
                precision=float(100 * r / max(1, m)),
                recall=float(100 * r / max(1, common["short"])),
            )
        )
    return choices, ans


def report(part, d, winners, draws=DRAWS):
    h, p, q = unpack(d)
    n = h[:, 0].astype(int)
    aa = np.column_stack([h[:, 2], q[:, :, :2].reshape(len(h), -1)])
    targets, groups = rivals(winners, True)
    base = f1(aa.sum(0))
    a = paired(
        part, n, base, f1(cluster_boot(aa, n, draws=draws)), ANS, targets, groups, "short_f1", draws
    )
    targets, groups = rivals(winners, False)
    for i, tag in enumerate(RAW[:2]):
        raw = p[:, :, i]
        a.extend(
            paired(
                part,
                n,
                100.0 * raw.sum(0) / n.sum(),
                100.0 * cluster_boot(raw, n, draws=draws),
                POINTERS,
                targets,
                groups,
                tag,
                draws,
            )
        )
    r = rows(part, n, list(POINTERS), draws, p[:, :, 2:], targets, groups, "named")
    return a, r
