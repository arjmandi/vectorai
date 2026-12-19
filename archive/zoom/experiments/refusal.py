"""Fit on one block, calibrate on answerless examples of the next, evaluate the remaining block."""

import json
import sys
from dataclasses import asdict
from itertools import product

import numpy as np

from src.answer_form import matches, requested
from src.data import OUT, RESULTS, squad
from src.flow import penalty, replay
from src.read import END, NULL, SCORE, START
from src.refusal import Selective, threshold

from .candidates import sample
from .common import Trial, bootstrap, hull, write

RATES = [0.05, 0.1, 0.2]


def part(start, n=4096):
    d = squad("v2")
    ids = sample(d, len(d.ids))[start:n]
    t = Trial("v2", rows=ids)
    y = np.array([bool(d.refs[i]) for i in ids])
    return t, y


def select():
    t, y = part(0, 2048)
    opts = {a: [] for a in RATES}
    for center, null, slope in product(
        [6, 8, 10, 12, 14, 16, 20], [0.0, 0.5, 1.0], [0.25, 0.5, 1.0, 2.0]
    ):
        ll = penalty(t.o, slope, center, null)
        for weight, cap in product(
            [0.05, 0.125, 0.25, 0.5, 1.0, 2.0], [-3.0, 0.0, 1.5, 3.0, 6.0, 20.0]
        ):
            f = Selective(weight, cap, slope, center, null)
            u = f.ceiling(t.p)
            s = u + ll
            w = s.argmax(1)
            best = s[t.i, w]
            gain = t.f1[t.i, w] * y
            n = 1 + (np.maximum.accumulate(s, axis=1)[:, :-1] < u[:, 1:]).sum(1)
            for a in RATES:
                v = threshold(best[~y], a)
                answer = best > v
                reads = np.minimum(n, (u > v).sum(1))
                opts[a].append(
                    dict(
                        **asdict(f),
                        positive=(gain * answer).sum() / y.sum(),
                        reads=reads.mean(),
                        false_accept=answer[~y].mean(),
                        zero=(reads == 0).mean(),
                    )
                )
    save = {}
    sweep = []
    tune, answers = part(2048, 4096)
    for a in RATES:
        rows = opts[a]
        for tag, price in [("quality", 0.0), ("balanced", 0.01), ("fast", 0.03), ("economy", 0.07)]:
            p = max(rows, key=lambda z: (z["positive"] - price * z["reads"], -z["reads"]))
            model = Selective(**{k: p[k] for k in ("weight", "cap", "slope", "center", "null")})
            val = model.scores(tune.p, tune.o).max(1)
            tau = threshold(val[~answers], a)
            sweep.append(dict(alpha=a, name=tag, threshold=tau, **p))
            save[f"{tag}-{int(a * 100)}"] = dict(
                alpha=a, tag=tag, model=asdict(model), threshold=tau
            )
            print(tag, a, round(p["reads"], 3), round(p["positive"], 3), round(tau, 3), flush=True)
    (OUT / "selective.json").write_text(json.dumps(save, indent=2) + "\n")
    write("refusal_parameters", sweep)


def controls(t):
    m = t.o[:, :, SCORE] - 0.5 * t.o[:, :, NULL]
    s = t.p + 1.5 * m
    w, n = replay(t.p, np.maximum(-16, penalty(t.o, 1.0, 13.0, 0.5)))
    sets = {"after": (w, n)}
    for k in range(1, 9):
        sets["raw" + str(k)] = (s[:, :k].argmax(1), np.full(len(w), k))
    for label, margin in [("margin", m), ("null", t.o[:, :, SCORE] - t.o[:, :, NULL])]:
        for tag, (a, cost) in sets.items():
            yield tag + "-" + label, (margin[t.i, a], a, cost)


def assess(split):
    config = json.loads((OUT / "selective.json").read_text())
    cal, f = part(2048, 4096)
    if split == "v2":
        t, y = part(4096, None)
    elif split == "adv":
        t = Trial("adv")
        y = np.ones(len(t.i), bool)
    else:
        raise ValueError(split)
    rows = []
    comp = []
    table = {}
    frontier = []
    negative = ~y

    def measure(name, a, w, cost, cut):
        accepted = w >= 0
        pp = np.maximum(0, w)
        val = np.where(y, t.f1[t.i, pp] * accepted, ~accepted)
        g = np.where(y, t.support[t.i, pp] * accepted, ~accepted)
        v = np.where(y, t.em[t.i, pp] * accepted, ~accepted)
        data = np.column_stack([val, v, g, cost, accepted, y, w])
        table[name] = data
        rows.append(
            dict(
                split=split,
                method=name,
                alpha=a,
                threshold=cut,
                n=len(y),
                positive=y.sum(),
                f1=val.mean(),
                exact=v.mean(),
                grounded=g.mean(),
                positive_f1=val[y].mean(),
                refusal_on_positive=(~accepted[y]).mean(),
                false_on_negatives=accepted[negative].mean() if negative.any() else "",
                reads=cost.mean(),
                reads_pos=cost[y].mean(),
                reads_neg=cost[negative].mean() if negative.any() else "",
                zero=(cost == 0).mean(),
                accept=accepted.mean(),
            )
        )
        return data

    cal_controls = dict(controls(cal))
    test_controls = dict(controls(t))
    for a in RATES:
        start = len(rows)
        table = {}
        for tag, (score, w, n) in test_controls.items():
            tau = threshold(cal_controls[tag][0][~f], a)
            measure(tag, a, np.where(score > tau, w, -1), n, tau)
        for tag in ["quality", "balanced", "fast", "economy"]:
            cfg = config[f"{tag}-{int(a * 100)}"]
            model = Selective(**cfg["model"])
            cut = cfg["threshold"]
            s = model.scores(t.p, t.o)
            w, n = model.replay(t.p, t.o, cut)
            full = np.where(s.max(1) > cut, s.argmax(1), -1)
            assert np.array_equal(w, full)
            for i in t.i:
                pick, used = model.read(t.p[i], lambda j, i=i: t.o[i, j], cut)
                assert pick == full[i] and used == n[i]
            result = measure(tag, a, w, n, cut)
            for k in range(1, 9):
                if k == 8:
                    threshold_k = cut
                else:
                    threshold_k = threshold(model.scores(cal.p, cal.o)[~f, :k].max(1), a)
                q = np.where(s[:, :k].max(1) > threshold_k, s[:, :k].argmax(1), -1)
                fixed = measure(tag + "-fixed" + str(k), a, q, np.full(len(q), k), threshold_k)
                if k == 8:
                    assert np.array_equal(
                        result[:, [0, 1, 2, 4, 5, 6]], fixed[:, [0, 1, 2, 4, 5, 6]]
                    )
            for other in [
                "after-margin",
                "after-null",
                "raw8-margin",
                "raw8-null",
                tag + "-fixed8",
            ]:
                for metric, col in zip(
                    ["f1", "em", "grounded", "reads", "accept"], range(5), strict=True
                ):
                    delta, lo, hi = bootstrap(result[:, col] - table[other][:, col], t.cluster)
                    comp.append(
                        dict(
                            method=tag,
                            alpha=a,
                            control=other,
                            metric=metric,
                            delta=delta,
                            lo=lo,
                            hi=hi,
                        )
                    )
            print(
                split,
                a,
                tag,
                round(result[:, 0].mean(), 4),
                round(n.mean(), 3),
                round((n == 0).mean(), 4),
                flush=True,
            )
        for tag in ["quality", "balanced", "fast", "economy"]:
            candidates = [
                r for r in rows[start:] if "fixed" in r["method"] or r["method"].startswith("raw")
            ]
            fixed = [r["method"] for r in candidates]
            cost = [r["reads"] for r in candidates]
            base = table[tag]
            if base[:, 3].mean() < 1:
                continue
            best, i, j, p = hull(cost, [r["f1"] for r in candidates], base[:, 3].mean())
            other = p * table[fixed[i]][:, 0] + (1.0 - p) * table[fixed[j]][:, 0]
            delta, lo, hi = bootstrap(base[:, 0] - other, t.cluster)
            frontier.append(
                dict(
                    method=tag,
                    alpha=a,
                    budget=base[:, 3].mean(),
                    left=fixed[i],
                    right=fixed[j],
                    left_weight=p,
                    other=best,
                    delta=delta,
                    lo=lo,
                    hi=hi,
                )
            )
        np.savez_compressed(
            RESULTS / f"refusal_{split}_{int(a * 100)}.npz",
            rows=t.rows,
            cluster=t.cluster,
            columns=["f1", "em", "grounded", "reads", "accepted", "truth", "winner"],
            **table,
        )
    write("refusal_" + split, rows)
    write("refusal_" + split + "_comp", comp)
    if frontier:
        write("refusal_" + split + "_frontier", frontier)


def form(split):
    t = Trial(split, 4096 if split == "v2" else 0)
    w, n = replay(t.p, np.maximum(-16, penalty(t.o, 1.0, 13.0, 0.5)))
    counts = []
    for i in t.i:
        idx = t.rows[i]
        q = t.data.queries[idx]
        start, end = t.o[i, w[i], [START, END]].astype(int)
        answer = t.data.docs[t.ids[i, w[i]]][start:end]
        kind = requested(q)
        if kind == "text":
            continue
        refs = t.data.refs[idx]
        counts.append(
            dict(
                row=idx,
                answerable=int(bool(refs)),
                valid_ref=int(any(matches(s, kind) for s in refs)),
                raw_f1=t.f1[i, w[i]],
                accepted=int(matches(answer, kind)),
            )
        )
    if counts:
        write("format_" + split, counts)
    print(
        split,
        "explicit formats",
        len(counts),
        "accepted",
        sum(r["accepted"] for r in counts),
        flush=True,
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "select":
            select()
        elif job == "format":
            for split in ["test", "adv", "v2"]:
                form(split)
        else:
            assess(job)
