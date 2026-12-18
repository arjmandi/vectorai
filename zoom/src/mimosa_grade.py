"""Lock one primary policy and two diagnostics, then grade without any refitting."""

import numpy as np

from .azalea_grade import META, TERMS
from .guten import check
from .mimosa_closure import NAMES, QUANTUM
from .mimosa_forecast import MAIN
from .mimosa_views import CHECKS, MASS, MODELS, PLANS, POLICIES, PRIME
from .tulip_grade import ADDITIONAL

LABELS = (*TERMS, *ADDITIONAL, "weighted")
CERTS = (*CHECKS, "above_greedy", "strict_upper", "max_gap")
PARTS = {"val": 16, "test": 60}


def flags():
    key = tuple(s.split("__")[0] for s in POLICIES)

    def includes(s):
        return np.array([s in text for text in key])

    def ends(s):
        return np.array([text.endswith("__" + s) for text in POLICIES])

    f = dict(
        direct=~includes("_transport_"),
        full=includes("_sentences_"),
        raw=np.array([s.startswith("raw_") for s in POLICIES]),
        aligned=np.array([s.startswith("aligned_") for s in POLICIES]),
        main=includes(MAIN + "_"),
        coupled=ends("coupled"),
        ordered=~ends("independent"),
        complete=includes("_all"),
        tiny=includes("_first16"),
        large=includes("_first1024"),
    )
    check(len(key) == 480 and f["main"].sum() == 30 and f["direct"].sum() == 420)
    check(f["coupled"].sum() == 96 and f["ordered"].sum() == 384 and f["full"].sum() == 240)
    check(np.all(f["aligned"] == ~f["raw"]))
    check(len(MODELS) * len(NAMES) == len(PLANS))
    return f


def selection(x):
    check(x.shape == (len(POLICIES), 3) and np.all((x >= 0) & (x <= 480)))
    f = flags()
    scores = x.astype("i8")
    top = scores[f["direct"]].max(0)

    def pick(mask):
        return min(
            np.flatnonzero(mask),
            key=lambda j: (-int((scores[j] - top).min()), -int(scores[j].sum()), POLICIES[j]),
        )

    i = POLICIES.index(PRIME)
    other = pick(f["main"] & f["coupled"])
    direct = pick(f["direct"])
    return dict(
        n=480,
        policy=PRIME,
        direct=POLICIES[direct],
        alternative=POLICIES[other],
        **dict(zip(META, scores[i], strict=True)),
        **{"max_" + k: v for k, v in zip(META, top, strict=True)},
    )


def book(views, panel, lost, ceiling, extra):
    f = flags()
    check(panel.shape == (30, len(POLICIES), 3, len(TERMS)))
    check(not panel[:, :, :, TERMS.index("broken")].any())
    check(not panel[:, f["full"], :, TERMS.index("partial")].any())
    coverage = panel[..., 0][:, f["full"]]
    check(coverage.shape == (len(panel), int(f["full"].sum()), 3))
    check((coverage <= ceiling[:, 2, None, :]).all())
    check(not lost[:, f["ordered"]].any() and not extra[f["full"], :, 1:].any())
    totals = np.concatenate([panel.sum(0), extra, views["gain"].sum(0)[:, :, None]], axis=2)
    losses = np.column_stack(((lost > 0).any(2).sum(0), lost.sum((0, 2))))
    c = views["proof"]
    a = {k: c[:, :, i] for i, k in enumerate(CHECKS)}
    cert = np.column_stack(
        [
            c.sum(0),
            (a["achieved"] > a["greedy"]).sum(0),
            (a["upper"] < a["independent"]).sum(0),
            (a["upper"] - a["achieved"]).max(0),
        ]
    )
    return dict(
        totals=totals,
        losses=losses,
        certificates=cert,
        probability=views["actual"].sum(0),
        account=views["mass"].sum(0),
    )


def inspect(bank, part):
    check(bank["names"].tolist() == list(POLICIES) and bank["plans"].tolist() == list(PLANS))
    for k, target in (("labels", LABELS), ("checks", CERTS), ("columns", MASS)):
        check(bank[k].tolist() == list(target))
    n = PARTS[part]
    check(bank["books"].shape == (n,) and len(np.unique(bank["books"])) == n)
    for k, shape in (
        ("totals", (len(POLICIES), 3, len(LABELS))),
        ("losses", (len(POLICIES), 2)),
        ("certificates", (len(PLANS), len(CERTS))),
        ("probability", (len(POLICIES), 3)),
        ("account", (len(PLANS), len(MASS))),
    ):
        check(bank[k].shape == (n, *shape) and np.isfinite(bank[k]).all())
    f = flags()
    t = bank["totals"]
    check((t >= 0).all() and (t[..., 0] <= 30).all() and not t[..., LABELS.index("broken")].any())
    check(not t[:, f["full"], :, LABELS.index("partial")].any())
    check(not t[:, f["full"], :, LABELS.index("cut")].any())
    check(
        (np.diff(t[:, f["ordered"], :, 0], axis=2) >= 0).all()
        and not bank["losses"][:, f["ordered"]].any()
    )
    p = bank["probability"]
    check(
        (np.diff(p[:, f["ordered"]], axis=2) >= -1e-8).all()
        and p.min() >= 0
        and p.max() <= 30 + 1e-8
    )
    a = bank["account"]
    check(np.allclose(a[:, :, :3].sum(2), 30, rtol=0, atol=6.01e-7))
    delta = (p - t[:, :, :, LABELS.index("weighted")] / QUANTUM).reshape(n, len(PLANS), -1)
    check((delta.max(2) <= a[:, :, 4] + a[:, :, 5] + 6.01e-7).all())
    check((delta.min(2) >= -a[:, :, 5] - 6.01e-7).all())
    return bank
