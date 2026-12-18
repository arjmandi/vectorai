"""Declare comparisons before opening the development or final grades."""

import numpy as np

from .azalea_grade import META, PROOFS, TERMS
from .guten import check
from .sycamore_display import ACTIVE, NAMES, PLANS, UNSEEN, registered
from .tulip_grade import CHECKS, LABELS

COUNT = dict(pilot=4, val=16, test=60)


def flags(names):
    names = tuple(names)
    check(names == NAMES or names == NAMES + (UNSEEN,))
    keys = [s.split("__")[0].split("_") for s in names]
    full = np.array([k[0] == "sentences" for k in keys])
    cue = np.array([k[0] == "guard" for k in keys])
    eligible = cue | full
    field = np.array([len(k) > 2 and k[2] in ACTIVE for k in keys])
    direct = ~field & eligible
    ordered = np.array([not s.endswith("__independent") for s in names]) & eligible
    coupled = np.array([s.endswith("__coupled") for s in names])
    literal = np.array([len(k) > 1 and k[1] == "literal" for k in keys])
    copy = np.array([len(k) > 1 and k[1] == "copy" for k in keys])
    first = np.array([len(k) > 1 and k[1] == "first" for k in keys])
    prefix = np.array([len(k) > 1 and k[1] == "prefix" for k in keys])
    check(
        full.sum() == cue.sum() == 360
        and field.sum() == 240
        and direct.sum() == 480
        and literal.sum() == 120
    )
    check(
        ordered.sum() == 576 and coupled.sum() == 144 and (copy & full & coupled & field).sum() == 8
    )
    return dict(
        full=full,
        cue=cue,
        direct=direct,
        field=field,
        eligible=eligible,
        copy=copy,
        ordered=ordered,
        coupled=coupled,
        literal=literal,
        first=first,
        prefix=prefix,
    )


def select(counts):
    check(counts.shape == (len(NAMES), 3) and np.all((counts >= 0) & (counts <= 480)))
    f = flags(NAMES)
    best = counts[f["direct"]].max(0)

    def pick(mask):
        candidates = np.flatnonzero(mask & f["coupled"])
        return max(
            candidates, key=lambda j: (int((counts[j] - best).min()), int(counts[j].sum()), -int(j))
        )

    fit = f["copy"] & f["field"]
    main = pick(fit & f["full"])
    other = pick(fit & f["cue"])
    control = pick(f["direct"] & f["full"])
    check(registered(NAMES[main])[-1] == UNSEEN)
    return dict(
        n=480,
        policy=NAMES[main],
        guard=NAMES[other],
        direct=NAMES[control],
        eligible=int(f["direct"].sum()),
        worst=int((counts[main] - best).min()),
        total=int((counts[main] - best).sum()),
        **dict(zip(META, counts[main], strict=True)),
        **{"best_" + k: v for k, v in zip(META, best, strict=True)},
    )


def verify_panel(names, views, panel, lost, extra, ceil):
    f = flags(names)
    whole = f["full"]
    check(panel.shape == (30, len(names), 3, len(TERMS)))
    check((panel[..., 0][:, whole] <= ceil[:, 2, None, :]).all())
    check(not panel[:, whole, :, TERMS.index("partial")].any())
    check(not panel[:, f["eligible"], :, TERMS.index("broken")].any())
    check(not extra[whole, :, 1:].any() and not lost[:, f["ordered"]].any())
    gain = views["gain"]
    proof = views["proof"]
    plans = PLANS if UNSEEN not in names else PLANS + (UNSEEN,)
    check(proof.shape == (30, len(plans), len(PROOFS)))
    check(
        (proof[:, :, 5] >= proof[:, :, 8]).all()
        and (proof[:, :, 8] >= proof[:, :, 7]).all()
        and (proof[:, :, 7] >= proof[:, :, 6]).all()
    )
    ids = [names.index(z + "__coupled" if z != UNSEEN else z) for z in plans]
    check(np.array_equal(proof[:, :, 7], gain[:, ids].sum(2)))
    cert = np.column_stack(
        [
            proof.sum(0),
            (proof[:, :, 7] == proof[:, :, 8]).sum(0),
            (proof[:, :, 7] > proof[:, :, 6]).sum(0),
            (proof[:, :, 8] < proof[:, :, 5]).sum(0),
            (proof[:, :, 8] - proof[:, :, 7]).max(0),
        ]
    )
    totals = np.concatenate((panel.sum(0), gain.sum(0)[:, :, None], extra), axis=2)
    losses = np.column_stack([lost.sum((0, 2)), (lost.sum(2) > 0).sum(0)])
    check(cert.shape == (len(plans), len(CHECKS)) and totals.shape == (len(names), 3, len(LABELS)))
    return dict(totals=totals, losses=losses, certificates=cert)
