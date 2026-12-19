"""Independent lexical diagnostics and whole-book summaries of protected exposures."""

import re
from pathlib import Path

import numpy as np

from .azalea_display import decode
from .azalea_grade import META, PROOFS, TERMS
from .azalea_scope import Guard
from .petal import check
from .tulip_display import ESTIMATES, MENUS

OUTSIDE = re.compile(
    r"\b(?:only|excepted|despite|although|however|notwithstanding|unless|otherwise|instead|rather|until|least|scarcely|hardly|rarely|little|few|neither|nor|free|devoid|omit|omitted|exclude|excluded|unable|unlikely|unlikelihood|impossible|prevent|prevented|avoid|avoided|doubt|doubtful|failed|failure|uncertain|whereas|apart|save)\b",
    re.I,
)
ADDITIONAL = ("extra", "cut", "omitted", "affected")
LABELS = (*TERMS, "predicted", *ADDITIONAL)
CHECKS = (*PROOFS, "settled", "improved", "conflicts", "maxgap")
ROOT = Path(__file__).resolve().parents[1]
COUNT = dict(val=16, test=60)


def groups(names):
    family = {}
    tags = [k.split("_")[0].removeprefix("thin").rstrip("168") for k in names]
    for k in ("whole", "raw", "margin", "slope", "pulse"):
        family[k] = np.array([t == k for t in tags])
    diagnostics = np.array([k in ("sentences", "unprotected") for k in names])
    check(np.array_equal(sum(family.values()), (~diagnostics).astype("i")))
    check([f.sum() for f in family.values()] == [20, 60, 15, 60, 60])
    family["direct"] = ~(diagnostics | family["pulse"])
    family["coupled"] = np.array([k.endswith("__coupled") for k in names])
    family["ordered"] = np.array([not k.endswith("__independent") for k in names]) & ~diagnostics
    return family


def select(counts, names=MENUS):
    check(tuple(names) == MENUS and counts.shape == (len(MENUS), 3))
    check(counts.dtype.kind in "iu" and (counts >= 0).all() and (counts <= 480).all())
    scores = counts.astype("i8")
    masks = groups(names)
    best = scores[masks["direct"]].max(0)

    def leader(which):
        ids = np.flatnonzero(masks[which] & masks["coupled"])
        return max(
            ids, key=lambda i: (int((scores[i] - best).min()), int(scores[i].sum()), -int(i))
        )

    j = leader("pulse")
    return dict(
        questions=480,
        policy=names[j],
        raw=names[leader("raw")],
        slope=names[leader("slope")],
        whole=names[leader("whole")],
        minimum=(scores[j] - best).min(),
        margin=(scores[j] - best).sum(),
        **dict(zip(META, scores[j], strict=True)),
        **{"best_" + k: v for k, v in zip(META, best, strict=True)},
    )


def risk(guard, prefix, runs):
    # Only a boundary sentence can be incomplete. Count a touched sentence once.
    seen = set()
    complete = set()
    visible = 0
    for a, b in runs:
        first, last = guard.sentence[a], guard.sentence[b - 1]
        seen.update(range(first, last + 1))
        lo = first + int(a > guard.bounds[first])
        hi = last + int(b == guard.bounds[last + 1])
        complete.update(range(lo, hi))
        visible += int(prefix[b] - prefix[a])
    n = cut = 0
    for j in seen:
        extra = int(prefix[guard.bounds[j + 1]] - prefix[guard.bounds[j]])
        n += extra
        cut += int(extra > 0 and j not in complete)
    check(0 <= visible <= n and (not n - visible or cut > 0))
    return n, cut, n - visible, int(n > visible)


def diagnostics(shelf, views, names):
    guard = Guard.from_shelf(shelf)
    flag = (
        np.asarray([bool(OUTSIDE.search(w)) for p in shelf.chunks for w in p.split()]) & ~guard.cue
    )
    prefix = np.r_[0, np.cumsum(flag)]
    extra = np.zeros((len(names), 3, len(ADDITIONAL)), "i8")
    for _, j, k, path in decode(views, names):
        if j == 0:
            cache = {}
        for h, runs in enumerate(path):
            if runs not in cache:
                cache[runs] = risk(guard, prefix, runs)
            extra[j, h] += cache[runs]
            if k == "sentences":
                check(cache[runs][1:] == (0, 0, 0))
    return extra


def stats(names, views, panel, lost, extra):
    degrees = (*ESTIMATES, *names[len(MENUS) :])
    proof = views["proof"]
    gain = views["gain"]
    check(proof.shape == (30, len(degrees), len(PROOFS)))
    check(
        (proof[:, :, 5] >= proof[:, :, 8]).all()
        and (proof[:, :, 8] >= proof[:, :, 7]).all()
        and (proof[:, :, 7] >= proof[:, :, 6]).all()
    )
    for j, name in enumerate(degrees):
        actual = name + "__coupled" if name in ESTIMATES else name
        check(np.array_equal(proof[:, j, 7], gain[:, names.index(actual)].sum(1)))
    row = np.column_stack(
        [
            proof.sum(0),
            (proof[:, :, 7] == proof[:, :, 8]).sum(0),
            (proof[:, :, 7] > proof[:, :, 6]).sum(0),
            (proof[:, :, 8] < proof[:, :, 5]).sum(0),
            (proof[:, :, 8] - proof[:, :, 7]).max(0),
        ]
    )
    metrics = np.concatenate([panel.sum(0), gain.sum(0)[:, :, None], extra], axis=2)
    losses = np.column_stack([lost.sum((0, 2)), (lost.sum(2) > 0).sum(0)])
    check(metrics.shape == (len(names), 3, len(LABELS)))
    return dict(totals=metrics, losses=losses, certificates=row)


def file(split):
    check(split in COUNT)
    return ROOT / "results" / ("tulip_" + split + "_books.npz")


def restore(split, names):
    with np.load(file(split)) as z:
        a = dict(z)
    n = COUNT[split]
    check(a["names"].tolist() == list(names) and a["labels"].tolist() == list(LABELS))
    check(a["checks"].tolist() == list(CHECKS))
    check(a["books"].shape == (n,) and len(np.unique(a["books"])) == n)
    check(a["totals"].shape == (n, len(names), 3, len(LABELS)))
    check(a["certificates"].shape == (n, len(ESTIMATES) + len(names) - len(MENUS), len(CHECKS)))
    check(a["losses"].shape == (n, len(names), 2))
    hits = a["totals"][..., 0]
    check((hits >= 0).all() and (hits <= 30).all())
    for j, k in enumerate(names):
        if not k.endswith("__independent"):
            check((a["losses"][:, j] == 0).all() and (np.diff(hits[:, j]) >= 0).all())
        if k != "unprotected":
            check((a["totals"][:, j, :, LABELS.index("broken")] == 0).all())
    return a
