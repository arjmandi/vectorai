"""Which live readers preserved complete evidence, and which actually ran faster?"""

import json
import sys
from dataclasses import dataclass

import numpy as np

from src.data import RESULTS
from src.guten import WIDTHS, check
from src.guten_acquire import MENU
from src.guten_price import interval, price_draws
from src.guten_session import ALL, BASE, DYNAMIC, PARALLEL, PRIMARY, READERS
from src.velocity_store import check_seals

from .common import write
from .guten_inspection_grade import path as offline_hits
from .guten_live import TABLE
from .guten_live_grade import HITS, ledger
from .guten_report import extract
from .guten_reveal import DECISION, read
from .reader_replay import compare, records

SEED = 201221
REPS = 10000
COLUMNS = (
    "encode",
    "search",
    "read",
    "format",
    "joint",
    "prepare",
    "model",
    "other",
    "compute",
    "decide",
)
PAID = (
    "rounds",
    "solves",
    "question_tokens",
    "question_padded",
    "tokens",
    "padded",
    "pairs",
    "split",
    "calls",
    "batches",
)
NAMES = ("summary", "alternatives", "limits", "comparisons", "origin", "breakdown")


@dataclass(frozen=True)
class Data:
    y: np.ndarray
    x: np.ndarray
    time: np.ndarray
    build: np.ndarray
    index: np.ndarray
    numbers: dict


def base():
    check_seals(
        "GUTEN-LIVE-GRADES",
        "GUTEN-TEST-INSPECTION-HITS",
        "GUTEN-TEST-GRADES",
        "GUTEN-LIVE-REPORT-CODE",
    )
    z, lookup = ledger()
    with np.load(HITS) as f:
        h = f["hits"]
    check(h.dtype == bool and h.shape == z["starts"].shape == (60, len(READERS), 30, 3))
    check((h[..., :-1] <= h[..., 1:]).all())
    meta = records(TABLE + "screens")
    summary = {r["book"]: r for r in records(TABLE + "books")}

    def counts(k):
        return np.array([[float(lookup[m["book"], name][k]) for name in READERS] for m in meta])

    t = counts("seconds")
    x = {k: counts(k) for k in (*COLUMNS, *PAID)}
    check((t > 0).all() and all((v >= 0).all() for v in x.values()))
    check(np.allclose(t, x["encode"] + x["search"] + x["read"] + x["format"], rtol=0, atol=1e-8))
    check(np.allclose(x["joint"], x["prepare"] + x["model"] + x["other"], rtol=0, atol=1e-8))
    check((x["tokens"] <= x["padded"]).all())
    extra = {
        k: np.array([float(summary[m["book"]][k]) for m in meta])
        for k in ("open", "setup", "index", "encode")
    }
    check(np.allclose(extra["index"], extra["open"] + extra["setup"], rtol=0, atol=1e-8))
    return Data(h, z["starts"], t, extra["encode"], extra["index"], x)


def quality(y, reference):
    return y >= reference[:, None] - 0.01 - 1e-12


def fastest(y, t):
    f = READERS.index(ALL)
    ok = quality(y, y[:, f])
    pool = ok & np.array([k not in DYNAMIC for k in READERS])
    check(pool[:, f].all())
    return np.argmin(np.where(pool, t, np.inf), axis=1), ok


def report(a):
    f = READERS.index(ALL)
    n, h, q, d = a.y.shape
    check(d == 3 and h == len(READERS))
    n_questions = n * q
    weight = price_draws(SEED, REPS, n)
    display = n_questions * d
    by_book = a.y.sum((2, 3))
    grade = weight @ by_book / display
    t = weight @ a.time
    one = weight @ a.index
    total = one + weight @ a.build
    select, eligible = fastest(grade, t)
    chosen = select[0]
    quality_bound = grade[:, f] - 0.01
    raw = a.y.sum((0, 2))
    seq = np.arange(len(t))
    times = {k: x.sum(0) for k, x in a.numbers.items()}
    overview = []
    contrasts = []
    decision = []
    detail = []
    answer = []
    for j, k in enumerate(READERS):
        delta, lo, hi = interval(grade[:, j] - grade[:, f])
        ratio, rl, rh = interval(t[:, f] / t[:, j])
        overview.append(
            dict(
                method=k,
                books=n,
                requests=n_questions,
                displays=display,
                short=raw[j, 0],
                mid=raw[j, 1],
                long=raw[j, 2],
                hits=raw[j].sum(),
                average=grade[0, j],
                delta=delta,
                low=lo,
                high=hi,
                qualifies=int(eligible[0, j]),
                confident=int(lo > -0.01),
                best=int(j == chosen),
                selected=(select[1:] == j).mean(),
                seconds=t[0, j],
                milliseconds=t[0, j] * 1000 / n_questions,
                index=one[0],
                open_total=t[0, j] + one[0],
                first=t[0, j] + total[0],
                relative=ratio,
                time_low=rl,
                time_high=rh,
                open_ratio=(t[0, f] + one[0]) / (t[0, j] + one[0]),
                cold_ratio=(t[0, f] + total[0]) / (t[0, j] + total[0]),
                **{p: int(times[p][j]) for p in PAID},
            )
        )
        for label in COLUMNS:
            detail.append(
                dict(
                    method=k,
                    component=label,
                    seconds=times[label][j],
                    share=times[label][j] / t[0, j],
                    ms=times[label][j] * 1000 / n_questions,
                )
            )
        if k not in DYNAMIC:
            continue
        for r, v in enumerate(READERS):
            hit = a.y[:, j].astype("i1") - a.y[:, r]
            moved = a.x[:, j] != a.x[:, r]
            mean, low, high = interval(grade[:, j] - grade[:, r])
            speed, u, b = interval(t[:, r] / t[:, j])
            row = dict(
                method=k,
                against=v,
                average=mean,
                low=low,
                high=high,
                changed=moved.any(-1).sum(),
                starts=moved.sum(),
                wins=(hit > 0).sum(),
                losses=(hit < 0).sum(),
                better=(hit.sum(2) > 0).sum(),
                worse=(hit.sum(2) < 0).sum(),
                ratio=speed,
                time_low=u,
                time_high=b,
            )
            for s, w in enumerate(WIDTHS):
                z, lower, upper = interval((weight @ hit[:, :, s].sum(1)) / n_questions)
                row.update({"delta" + str(w): z, "lo" + str(w): lower, "hi" + str(w): upper})
            contrasts.append(row)
        for tag, i in (
            ("full", np.full(len(t), f)),
            ("fixed", np.full(len(t), chosen)),
            ("reselected", select),
        ):
            rate, lower_speed, u = interval(t[seq, i] / t[:, j])
            ready, l2, u2 = interval((t[seq, i] + one) / (t[:, j] + one))
            cold, l3, u3 = interval((t[seq, i] + total) / (t[:, j] + total))
            credit, l4, u4 = interval(grade[:, j] - grade[seq, i])
            answer.append(
                dict(
                    method=k,
                    control=tag,
                    observed=READERS[i[0]],
                    ratio=rate,
                    ratio_low=lower_speed,
                    ratio_high=u,
                    ready=ready,
                    ready_low=l2,
                    ready_high=u2,
                    cold=cold,
                    cold_low=l3,
                    cold_high=u3,
                    delta=credit,
                    low=l4,
                    high=u4,
                )
            )
        alt, al, ah = interval(t[seq, select] / t[:, j])
        solved = ratio >= 2 and alt >= 2 and lo > -0.01
        decision.append(
            dict(
                method=k,
                control=READERS[chosen],
                average=grade[0, j],
                minimum=quality_bound[0],
                low=lo,
                high=hi,
                quality=int(lo > -0.01),
                ratio=ratio,
                speed_low=rl,
                speed_high=rh,
                alternative=alt,
                alt_low=al,
                alt_high=ah,
                speed=int(ratio >= 2),
                fixed=int(alt >= 2),
                passed=int(solved),
                strong=int(solved and rl >= 2 and al >= 2),
                draws=REPS,
                seed=SEED,
            )
        )
    return overview, answer, decision, contrasts, detail


def compare_offline(a):
    bank = read("test")
    selected = json.loads(DECISION.read_bytes())["cap"]
    original = extract("test")
    with np.load(offline_hits("test")) as f:
        approved = f["hits"]
    checks = records(TABLE + "checks")
    for j, k in enumerate(READERS):
        if k in BASE:
            label = k
            r = original.methods.index(k)
            x = original.x[:, :, r]
            y = original.hits[:, :, r]
        else:
            label = k if k not in (PRIMARY, ALL, PARALLEL) else "choose_" + selected
            r = MENU.index(label)
            x = bank["starts"][:, :, r]
            y = approved[:, :, r]
        changed = x != a.x[:, j]
        delta = a.y[:, j].astype("i1") - y
        cases = [u for u in checks if u["method"] == k]

        def num(key, cases=cases):
            return sum(int(p[key]) for p in cases) if cases else -1

        yield dict(
            method=k,
            comparison=label,
            previous=int(y.sum()),
            actual=int(a.y[:, j].sum()),
            changed=changed.any(2).sum(),
            starts=changed.sum(),
            wins=(delta > 0).sum(),
            losses=(delta < 0).sum(),
            difference=delta.mean(),
            acquired=num("acquired"),
            changed_terms=num("different"),
            scores_vs_live_full=num("scores"),
            views_vs_live_full=num("displays"),
            certified=num("certificates"),
        )


def run(export):
    a = base()
    v, w, x, y, z = report(a)
    for name, b in zip(NAMES, (v, w, x, y, list(compare_offline(a)), z), strict=True):
        tag = TABLE + name
        if export:
            check(not (RESULTS / (tag + ".csv")).exists())
            write(tag, b)
        print(name, compare(records(tag), b))
    print(x)


if __name__ == "__main__":
    check(len(sys.argv) == 2 and sys.argv[1] in ("verify", "export"))
    run(sys.argv[1] == "export")
