"""Paired source-level bootstrap. Read the entire registered panel or refuse to grade."""

import argparse
import json
from collections import Counter

import numpy as np
from qa_data import MANIFEST, ROOT
from qa_direct import MODES
from qa_run import ALL, RATES, RECEIPT, SCOPE, lock, names, verify_case

from common import save_csv, save_json

DRAWS = 10000
PRIMARY = ("rrse", "verified")
MULTIPLICITY = len(RATES) * len(SCOPE) * len(PRIMARY)
RIVALS = tuple(m for m in ALL if m != "field") + ("selector",)
QUESTIONS = (
    "verified",
    "located",
    "exact",
    "f1",
    "zoom_48",
    "zoom_112",
    "zoom_224",
    "surface_48",
    "surface_112",
    "surface_224",
)
COUNTS = (
    "tokens",
    "top1",
    "exact_document",
    "nq",
    "missing",
    "eligible_48",
    "eligible_112",
    "eligible_224",
    *QUESTIONS,
)


def draws(groups, seed):
    u, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    n = len(u)
    out = np.ones((DRAWS + 1, n))
    out[1:] = rng.multinomial(n, np.full(n, 1.0 / n), size=DRAWS)
    return out[:, inverse]


def gain(scores, method, rivals, sign=1, adjust=1):
    r = np.asarray([scores[m] for m in rivals])
    j = (sign * r).argmax(0)
    top = r[j, np.arange(len(j))]
    delta = sign * (scores[method] - top)
    a = 0.025 / adjust
    lo, hi, L, U = np.quantile(delta[1:], [0.025, 0.975, a, 1 - a])
    return dict(
        method=method,
        rival=rivals[j[0]],
        score=scores[method][0],
        best=top[0],
        gain=delta[0],
        lo=lo,
        hi=hi,
        sim_lo=L,
        sim_hi=U,
        passes=int(L > 0),
    )


def outcome(x, m):
    if m == "teacher":
        return x["teacher"]
    return x["outcomes"][x["selected"] if m == "selector" else m]


def values(entries, method, w):
    out = [outcome(x, method) for x in entries]

    def col(k):
        return np.array([a[k] for a in out])

    def percent(num, den, root=False):
        a, b = w @ num, w @ den
        assert np.all(b > 0)
        return 100 * (np.sqrt(a / b) if root else a / b)

    metrics = dict(
        rrse=percent(col("sse"), np.array([x["energy"] for x in entries]), True),
        centered=percent(col("sse"), col("center"), True),
        top1=percent(col("top1"), col("tokens")),
        exact_document=percent(col("exact_document"), np.ones(len(out))),
    )
    for k in QUESTIONS:
        metrics[k] = percent(col(k), col("nq"))
    metrics["mean_zoom"] = (metrics["zoom_48"] + metrics["zoom_112"] + metrics["zoom_224"]) / 3
    summary = dict(method=method, rrse=metrics["rrse"][0], centered=metrics["centered"][0])
    for key in COUNTS:
        summary[key] = float(col(key).sum()) if key == "f1" else int(col(key).sum())
    hard = sum(a.get("write", {}).get("hard", 0) for a in out)
    broad = sum(a.get("write", {}).get("profile") == "broad" for a in out)
    if method == "selector":
        # Conservative sum of independent fits including each setup.
        fits = [
            sum(v["write"]["fit_s"] for k, v in x["outcomes"].items() if k not in ("field", *MODES))
            for x in entries
        ]
    else:
        fits = [a["write"]["fit_s"] for a in out] if method != "teacher" else []
    cost = dict(
        method=method,
        hard=hard,
        broad=broad,
        mean_fit_s=float(np.mean(fits)) if fits else "",
        mean_read_s=col("read_s").mean(),
        mean_wall_s="",
        mean_solve_s="",
        mean_lex_s="",
        mean_qa_s="",
        peak_reader_bytes="",
    )
    if method != "teacher":
        cost.update(
            mean_wall_s=col("wall_s").mean(),
            mean_solve_s=col("solve_s").mean(),
            mean_lex_s=col("lex_s").mean(),
            mean_qa_s=col("qa_s").mean(),
            peak_reader_bytes=int(col("peak").max()),
        )
    return metrics, summary, cost


def discordance(entries, rival):
    counts = Counter(both=0, field_only=0, other_only=0, neither=0, unique_field=0)
    cases = {}
    teacher = Counter(both=0, field_only=0, other_only=0, neither=0)
    losses = []
    for x in entries:
        rows = {k: outcome(x, k)["trace"] for k in (*RIVALS, "field", "teacher")}
        for j, r in enumerate(rows["field"]):
            assert all(t[j]["qid"] == r["qid"] for t in rows.values())
            qid = r["qid"]
            for key, bag in ((rival, counts), ("teacher", teacher)):
                a, b = r["verified"], rows[key][j]["verified"]
                event = ("neither", "other_only", "field_only", "both")[2 * a + b]
                bag[event] += 1
                if event == "other_only" and key == "teacher":
                    losses.append((x["i"], qid))
                if key != rival or a == b:
                    continue
                other = [m for m in RIVALS if rows[m][j]["verified"]]
                if a and not other:
                    bag["unique_field"] += 1
                cases.setdefault(
                    event,
                    dict(
                        source=x["i"], qid=qid, field=r, direct=rows[key][j], other_verified=other
                    ),
                )
    return dict(
        rival=rival,
        counts=dict(counts),
        vs_teacher=dict(teacher),
        teacher_losses=losses,
        examples=cases,
    )


def collect(scope, cap, packets=True):
    expected = json.loads(MANIFEST.read_text())[scope]
    experiment = lock()
    records = []
    for i, rec in enumerate(expected):
        path, folder = names(scope, i, cap)
        if not path.exists():
            raise ValueError(f"Incomplete panel at source {i}")
        x = json.loads(path.read_text())
        assert (x["scope"], x["cap"], x["i"], x["lock"]) == (scope, cap, i, experiment)
        assert (x["uid"], x["group"], x["rows"]) == (rec["uid"], rec["source"], rec["n"])
        if packets:
            verify_case(x, folder)
        records.append(x)
    return records


def aggregate(entries, seed):
    groups = [x["group"] for x in entries]
    w = draws(groups, seed)
    summary = []
    cost = []
    stats = {}
    for k in ("teacher", "field", *RIVALS):
        stats[k], row, timing = values(entries, k, w)
        summary.append(row)
        cost.append(timing)
    tests = []
    for key in stats["field"]:
        sign = -1 if key in ("rrse", "centered") else 1
        scores = {method: vals[key] for method, vals in stats.items()}
        for panel, ref in [
            ("all", RIVALS),
            ("unsupervised", MODES),
            ("local", ["local"]),
            ("once", ["once"]),
            ("frozen", ["one"]),
            ("teacher", ["teacher"]),
        ]:
            main = key in PRIMARY and panel == "all"
            result = gain(scores, "field", ref, sign, MULTIPLICITY if main else 1)
            if not main:
                result.update(sim_lo="", sim_hi="", passes="")
            tests.append(dict(metric=key, panel=panel, primary=int(main), **result))
    main = [r for r in tests if r["primary"]]
    assert len(main) == len(PRIMARY)
    verified = next(t["rival"] for t in main if t["metric"] == "verified")
    stats = dict(
        groups=len(set(groups)),
        passages=len(entries),
        packets=len(entries) * len(ALL),
        questions=sum(x["questions"] for x in entries),
        tokens=sum(x["rows"] for x in entries),
        raw_bytes=sum(x["source_bytes"] for x in entries),
        record_bytes=sum(x["cap"] for x in entries),
        at_least_source=sum(x["cap"] >= x["source_bytes"] for x in entries),
        seed=seed,
        draws=DRAWS,
        selector=dict(Counter(x["selected"] for x in entries)),
        peak_writer_bytes=max(x["writer_peak"] for x in entries),
        total_encoder_s=sum(x["encode_s"] for x in entries),
        total_s=sum(x["elapsed_s"] for x in entries),
        passed=sum(t["passes"] for t in main),
        discordance=discordance(entries, verified),
    )
    return summary, cost, tests, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scope", choices=SCOPE)
    parser.add_argument("cap", choices=RATES, type=int)
    parser.add_argument(
        "--archived",
        action="store_true",
        help="Recompute from scored receipts without local packets",
    )
    args = parser.parse_args()
    if not RECEIPT.exists():
        raise FileNotFoundError("Missing preregistration")
    entries = collect(args.scope, args.cap, not args.archived)
    seed = 698123 + 100 * SCOPE.index(args.scope) + RATES.index(args.cap)
    summary, cost, tests, stats = aggregate(entries, seed)
    prefix = f"qa-{args.scope}-{args.cap}"
    for label, table in (("summary", summary), ("costs", cost), ("comparisons", tests)):
        save_csv(ROOT / f"{prefix}-{label}.csv", table)
    save_json(ROOT / f"{prefix}-audit.json", stats)
    for x in tests:
        if x["primary"]:
            print(x)
    print("verified", prefix, stats["packets"], stats["passed"])


if __name__ == "__main__":
    main()
