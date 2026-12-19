"""Choose passes on development and compare complete settings on whole books."""

from collections import defaultdict

import numpy as np

from .guten import check
from .mimosa_forecast import ALL, BY_NAME, MAIN

METRICS = (
    "logloss",
    "interval",
    "doc",
    "forced_doc",
    "first_doc",
    "hit1",
    "hit16",
    "hit128",
    "hit1024",
)
DRAWS = 10000
SEED = 342962


def settings(choice):
    seen = set()
    out = []
    for row in choice:
        option = BY_NAME[row["option"]]
        check(option.meeting == row["model"] and row["model"] not in seen)
        seen.add(row["model"])
        out.append(option)
    check(list(dict.fromkeys(o.meeting for o in ALL)) == [o.meeting for o in out])
    return tuple(out)


def summary(rows, options, books):
    keys = (
        "questions",
        "intervals",
        "largest",
        "words",
        "empty_probability",
        "mass_error",
        "retained1",
        "retained16",
        "retained128",
        "retained1024",
        "missing",
        "outside",
        "long",
        "multiple",
        "present",
        "empty",
        "right_empty",
        *METRICS,
    )
    scores = defaultdict(list)
    check(
        [(int(row["book"]), row["option"]) for row in rows]
        == [(int(b), s.name) for b in books for s in options]
    )
    for row in rows:
        scores[row["option"]].append([float(row[k]) for k in keys])
    a = np.array([scores[s.name] for s in options])
    check(np.isfinite(a).all() and (a[:, :, 0] == 30).all())
    for name in (
        "questions",
        "intervals",
        "largest",
        "words",
        "missing",
        "outside",
        "long",
        "multiple",
        "present",
    ):
        check(np.all(np.ptp(a[:, :, keys.index(name)], axis=0) == 0))
    n = 30 * len(books)
    summaries = []
    for s, x in zip(options, a, strict=True):
        t = dict(zip(keys, x.sum(0), strict=True))
        for key in ("largest", "mass_error"):
            t[key] = x[:, keys.index(key)].max()
        for key in list(t):
            if key in ("logloss", "empty_probability") or key.startswith("retained"):
                t[key] /= n
            elif key != "mass_error":
                t[key] = int(t[key])
        summaries.append(dict(model=s.meeting, option=s.name, **t))
    return summaries, a[:, :, [keys.index(k) for k in METRICS]]


def choose(table):
    check([r["option"] for r in table] == [s.name for s in ALL])
    arms = defaultdict(list)
    for r in table:
        p = BY_NAME[r["option"]]
        loss = float(r["logloss"])
        check(np.isfinite(loss) and p.meeting == r["model"])
        arms[p.meeting].append((loss, p.epoch, int(p.adjustment), p.name))
    chosen = []
    for key, candidates in arms.items():
        loss, epoch, adjustment, name = min(candidates)
        chosen.append(
            dict(model=key, option=name, epoch=epoch, adjustment=adjustment, logloss=loss)
        )
    settings(chosen)
    return chosen


def paired(a, options, draws=DRAWS):
    models = [o.meeting for o in options]
    m = models.index(MAIN)
    n = a.shape[1]
    check(a.shape == (len(models), n, len(METRICS)))
    rng = np.random.default_rng(SEED)
    counts = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=draws)])
    rivals = {k: [i] for i, k in enumerate(models) if i != m}
    rivals.update(
        extended_controls=[
            i for i, p in enumerate(options) if p.kind == "aligned" and p.mode != "transport"
        ],
        all_controls=[i for i, p in enumerate(options) if p.mode != "transport"],
        all_other=[i for i in range(len(models)) if i != m],
    )
    out = []
    for h, k in enumerate(METRICS):
        sign = -1 if k == "logloss" else 1
        divisor = n * 30 / (1 if k == "logloss" else 100)
        t = (counts @ a[:, :, h].T) * sign / divisor
        for label, idx in rivals.items():
            winner = idx[np.argmax(t[0, idx])]
            diff = t[:, m] - t[:, idx].max(1)
            lo, hi = np.quantile(diff[1:], [0.025, 0.975])
            out.append(
                dict(
                    metric=k,
                    option=options[m].name,
                    against=label,
                    rival=options[winner].name,
                    size=len(idx),
                    questions=n * 30,
                    books=n,
                    proposed=t[0, m] * sign,
                    control=t[0, winner] * sign,
                    gain=diff[0],
                    lo=lo,
                    hi=hi,
                    positive=int((diff[1:] > 0).sum()),
                    tied=int((diff[1:] == 0).sum()),
                    draws=draws,
                    seed=SEED,
                )
            )
    return out
