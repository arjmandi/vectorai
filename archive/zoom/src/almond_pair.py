"""Whole-title comparisons. Choices are locked on independent calibration pages."""

import numpy as np

from . import saffron_stats, tarragon_labels
from .almond_panel import READERS, unpack
from .borage_pair import FIRST
from .caraway_stats import DRAWS, SEED, ci, cluster_boot, ordered
from .chervil_field import METHODS, PRIMARY
from .fennel import NAMES
from .guten import check
from .tarragon_stats import PANELS

INDEX = METHODS.index(PRIMARY)
HYPOTHESIS = READERS.index("almond_address")
TESTED = READERS[2:]


def split(data, historical, part):
    new = {}
    for k in PANELS[part]:
        n = historical[k].shape[1]
        q = data[k]
        check(np.array_equal(q[:, :n], historical[k]))
        new[k] = ordered(np.column_stack([q[:, :4], q[:, n:]]))
    return new


def arrays(rows, n):
    a = rows[:, :n]
    b = np.column_stack([a[:, :4], rows[:, n:]])
    head, old, former = unpack(a, 2)
    _, new, later = unpack(b, len(TESTED))
    return head, np.concatenate([old, new], axis=1), np.concatenate([former, later], axis=1)


def formula(x):
    p = x[..., 4:].reshape((*x.shape[:-1], len(READERS), len(METHODS), 2, 2))
    t = x[..., None, None, 1:3]
    ratio = 200 * p[..., 1] / np.maximum(p[..., 0] + t, 1e-12)
    return ratio.reshape(*x.shape[:-1], -1, 2)


def answer(part, head, qa, draws=DRAWS):
    n = head[:, 0]
    x = np.column_stack([head, qa.reshape(len(head), -1)])
    point = formula(x.sum(0))
    y = formula(cluster_boot(x, n, draws=draws))
    direct = np.array([not name.endswith(("_half", "_strong")) for name in METHODS])
    ids = np.arange(len(READERS) * len(METHODS)).reshape(len(READERS), -1)
    names = [r + "_" + t for r in READERS for t in METHODS]
    marker = ids[HYPOTHESIS, INDEX]
    positions = {reader: ids[j, INDEX] for j, reader in enumerate(READERS[2:], 2)}
    groups = {reader: [ids[j, INDEX]] for j, reader in enumerate(READERS)}
    groups.update(
        frozen_direct=ids[:2, direct].ravel(),
        address_direct=ids[HYPOTHESIS, direct],
        direct=ids[:, direct].ravel(),
        controls=np.delete(ids.ravel(), marker),
        address_independent=[ids[HYPOTHESIS, METHODS.index("field_independent")]],
        address_one=[ids[HYPOTHESIS, METHODS.index("field_one")]],
    )
    out = []
    for group, idx in groups.items():
        best = y[:, idx].max(1)
        for tag, i in positions.items():
            if i in idx:
                continue
            for j, label in enumerate(("long", "short")):
                leader = idx[int(point[idx, j].argmax())]
                val = point[i, j]
                ref = point[leader, j]
                d = y[:, i, j] - best[:, j]
                out.append(
                    dict(
                        part=part,
                        metric="f1",
                        design=tag,
                        name=names[i],
                        width=label,
                        against=group,
                        leader=names[leader],
                        n=int(n.sum()),
                        titles=len(n),
                        controls=len(idx),
                        patterns=len(names),
                        mine=val,
                        rival=ref,
                        delta=val - ref,
                        **ci(d, 2),
                        seed=SEED,
                        draws=draws,
                    )
                )
    return out


def positions(m):
    return [0, tarragon_labels.BLOCK, *[m + j * len(NAMES) for j in range(len(TESTED))]]


def paired(rows, former, info, k, selected, draws=DRAWS):
    head, qa, views = arrays(rows, former.shape[1])
    check(np.array_equal(rows[:, : former.shape[1]], former))
    names = info["names"]
    n = len(names) - len(TESTED) * len(NAMES)
    start = positions(n)
    check(len(names) == views.shape[1] and np.asarray(selected).shape == (len(READERS),))
    check(all(0 <= i < len(NAMES) for i in selected))
    for j in start:
        check(all(str(names[j + i]).endswith("_" + name) for i, name in enumerate(NAMES)))
    direct = info["direct"]
    matched = info["matched"] & direct
    check((direct[:n]).sum() == 930 and matched[:n].sum() == 616)
    candidate = start[HYPOTHESIS]
    eligible = (np.arange(len(names)) >= candidate) & (
        np.arange(len(names)) < candidate + len(NAMES)
    )
    targets = {"fixed": candidate + FIRST, "selected": candidate + selected[HYPOTHESIS]}
    rivals = dict(
        direct=np.flatnonzero(direct),
        matched=np.flatnonzero(matched),
        historical=np.flatnonzero(direct[:n]),
        address_direct=np.flatnonzero(eligible & direct),
        address_matched=np.flatnonzero(eligible & matched),
        prior_readers=np.arange(candidate),
    )
    for i, r in enumerate(READERS[:-1]):
        rivals[r + "_fixed"] = [start[i] + FIRST]
        rivals[r + "_selected"] = [start[i] + selected[i]]
    out = answer(k, head, qa, draws)
    screens = saffron_stats.rows(
        k, head[:, 0].astype("i"), names, draws, views, targets, rivals, "text"
    )
    return out + screens
