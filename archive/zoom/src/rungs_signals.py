"""Convert evidence at a paid depth to a predicted value for the next four layers."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .absence_policy import KNOTS, boundary, masses, project
from .enumeration import canonical, fingerprint, intervals
from .enumeration_price import MINIMUM, counts
from .membership import endpoints, vocabulary
from .tally_data import STAGES, encode

SUPPORT = KNOTS * 2
SEED = 58517
BASE_COLUMNS = 21


def order(rows):
    # No release sequence, question identifiers, answer tags or learned quantities.
    keys = [
        sha256((" ".join(q.x.question) + "\x00" + " ".join(q.x.words)).encode()).digest()
        for q in rows
    ]
    return np.array(sorted(range(len(rows)), key=keys.__getitem__))


def top(x, n, fill=0.0):
    y = np.sort(x)[::-1]
    return np.r_[y, np.full(n, fill)][:n]


def entropy(p):
    return float(-p @ np.log(np.maximum(1e-40, p)))


def probabilities(s):
    v = np.exp(s - s.max())
    return v / v.sum()


def summarize(x, inputs):
    u = [w.casefold() for w in x.question]
    v = [w.casefold() for w in x.words]
    text = " ".join(x.words)
    present = set(u)
    stats = [
        sum(map(len, inputs.pieces)),
        len(inputs.pieces),
        inputs.offset,
        len(u),
        len(v),
        len(text),
        len(set(v)),
        len(set(u) & set(v)),
        sum(w in present for w in v),
        sum(ch.isupper() for ch in text),
        sum(ch.isdigit() for ch in text),
        text.count(","),
        text.count("."),
        *[int(w in u) for w in ("who", "where", "what", "which", "how", "when", "and", "of")],
    ]
    if len(stats) != BASE_COLUMNS:
        raise ArithmeticError("Wrong number of size features")
    return stats


@dataclass(frozen=True)
class Features:
    values: tuple
    menu: dict
    top: tuple


def signal(decision, x, raw, head):
    from .census import solve

    panel = solve(endpoints(raw, decision.temperature, decision.fee), vocabulary(x.words), MINIMUM)
    w = panel.mixture(head, decision.trust, decision.head, decision.null)
    p, e = panel.probabilities(w)
    display = decision.read(x, panel, w)
    lead = top(p, 8)
    doubt = 1 - max(e, lead[0])
    path = panel.mixture()
    direct = probabilities(np.asarray(head, float))
    gap = p - decision.price
    v = [
        doubt,
        e,
        *lead,
        lead[0] - e,
        lead[0] - lead[1],
        abs(lead[0] - e),
        p.sum(),
        p @ p,
        np.minimum(p, 1 - p).sum(),
        gap.clip(min=0).sum() + decision.price - e,
        min(abs(gap), default=1.0),
        *[len(t) for t in display.values()],
        *w,
        *path,
        *direct,
        entropy(w),
        entropy(path),
        entropy(direct),
        np.abs(direct - path).sum(),
        *(head - np.max(head)),
        *np.clip(panel.logz, -100, 100),
    ]
    for s in np.asarray(raw, float).T:
        t = top(s, 4, -30.0)
        v.extend((*t, t[0] - t[1], np.mean(s), np.std(s), entropy(probabilities(s))))
    best = ()
    extra = [0] * 9
    if len(p):
        j = int(p.argmax())
        best = tuple(map(int, panel.spans[j]))
        lft, rgt = best
        txt = " ".join(x.words[lft:rgt])
        extra = [
            rgt - lft,
            len(txt),
            lft / len(x.words),
            rgt / len(x.words),
            txt.casefold() in " ".join(x.question).casefold(),
            txt.isupper(),
            txt[:1].isupper(),
            txt.isdigit(),
            " ".join(x.words).count(txt),
        ]
    v.extend(extra)
    v.extend(sum(t - s for s, t in a) for a in display.values())
    if not np.isfinite(v).all() or not 0 <= doubt <= 1:
        raise ArithmeticError("Invalid features")
    return Features(tuple(v), display, best)


def combine(early, later):
    a = set(early.menu["center"])
    b = set(later.menu["center"])
    return [
        *later.values,
        *(np.asarray(later.values[:30]) - early.values[:30]),
        early.top == later.top,
        a == b,
        len(a & b),
        len(a - b),
        len(b - a),
        *[early.menu[k] == later.menu[k] for k in early.menu],
    ]


def columns(data, obs, choices, *, training):
    settings = [choices[f"count{k}"] for k in STAGES]
    if len({s.epoch for s in settings}) != 1:
        raise ValueError("Check common reader")
    x, y, labels, folds = [], [], [], []
    for row, (fields, heads) in zip(data, obs, strict=True):
        if training != bool(row.tags):
            raise ValueError("Validation features require masked inputs")
        q = row.x
        base = summarize(q, encode(q))
        a, b = [signal(settings[k], q, fields[k], heads[k]) for k in range(2)]
        x.append([*base, *a.values])
        y.append(combine(a, b))
        if training:
            gold = canonical(q, intervals(row.tags))
            final = settings[2].decide(q, (fields, heads))
            one = []
            for view in (a.menu, b.menu, final):
                h, p, right = counts(gold, canonical(q, view["center"]))
                one.append([h, p, max(1, len(gold)), 1 - right])
            labels.append(one)
            folds.append(int(fingerprint(q.words), 16) // 10 % 5)
    return np.array(x, "f"), np.array(y, "f"), np.array(labels), np.array(folds)


def model(x, targets):
    from catboost import CatBoostRegressor

    f = CatBoostRegressor(
        loss_function="MultiRMSE",
        # A forecast can put no mass at all on the most extreme support knots.
        allow_const_label=True,
        iterations=180,
        depth=5,
        learning_rate=0.065,
        l2_leaf_reg=6,
        border_count=64,
        random_seed=SEED,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    return f.fit(x, targets)


def predict(f, x):
    return np.asarray(f.predict(x, thread_count=1), float)


def fit(x, y, labels, folds):
    if labels.shape != (len(x), 3, 4) or set(folds) != set(range(5)):
        raise ValueError("Check training data")
    h, p, g, err = labels.transpose(2, 0, 1)
    r = 2 * h[:, 2].sum() / (p[:, 2] + g[:, 2]).sum()
    reward = 2 * h - r * p
    mid, total = (reward[:, 1:] - reward[:, :1]).T
    target = np.column_stack((reward[:, 2] - reward[:, 1], err[:, 1]))
    xy = np.column_stack((x, y))
    oof = np.full(len(x), np.nan)
    for k in range(5):
        val = folds == k
        oof[val] = predict(model(xy[~val], target[~val]), xy[val])[:, 0]
    knots = project(oof.clip(-4, 4), SUPPORT)
    first = model(x, np.column_stack((mid, total, err[:, 0], knots)))
    second = model(xy, target)
    return (
        first,
        second,
        {
            "r": float(r),
            "n": len(x),
            "first": x.shape[1],
            "later": xy.shape[1],
            "folds": len(set(folds)),
            "smallest": np.bincount(folds).min(),
            "average": oof.mean(),
            "actual": target[:, 0].mean(),
            "rmse": ((oof - target[:, 0]) ** 2).mean() ** 0.5,
            "clipped": (abs(oof) > 4).sum(),
        },
    )


def entry(x, predictions):
    c = x[:, 0].astype(np.int64)
    if np.any(c <= 0) or not np.array_equal(c, x[:, 0]):
        raise ValueError("Invalid input charge")
    expected = predictions[:, :2].clip(-4, 4)
    a, total = expected.T
    weights = masses(predictions[:, 3:])
    knots = SUPPORT + (total - a - weights @ SUPPORT)[:, None]
    h = boundary(a, weights, knots)
    check = a + (weights * (knots - h[:, None]).clip(min=0)).sum(1)
    if not np.allclose(h, check, atol=1e-10, rtol=0.0):
        raise ArithmeticError("Broken entry value")
    values = dict(
        index=h / c,
        mean=np.maximum(a, total / 2) / c,
        myopic=a / c,
        jump=total / (2 * c),
        error=predictions[:, 2].clip(0, 1) / c,
        doubt=x[:, BASE_COLUMNS].astype(float) / c,
    )
    return c, values, (knots / c[:, None], weights)


def next_prices(x, y, predictions):
    c = x[:, 0].astype(np.int64)
    return dict(
        index=predictions[:, 0].clip(-4, 4) / c,
        error=predictions[:, 1].clip(0, 1) / c,
        doubt=y[:, 0].astype(float) / c,
    )
