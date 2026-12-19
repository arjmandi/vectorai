"""Group-preserving paired comparisons with rival selection inside each resample."""

import argparse
import json

import numpy as np
from budget import cap_for
from common import BOOK_CAPS, BOOKS, CACHE, OUTPUT, PERCENTS, TASKS, save_csv
from evaluate import MODES, NOVEL_RIVALS, SCORES, SEMANTIC_RIVALS
from fit import log_path, record_path
from record import Payload

DRAWS = 10_000
SEED = 681927
PRIMARY = 7


def weights(strata, seed, draws=DRAWS):
    """First row computes the actual estimate. All later rows are paired draws."""
    rng = np.random.default_rng(seed)
    w = np.ones((draws + 1, len(strata)))
    for group in np.unique(strata):
        match = np.flatnonzero(strata == group)
        p = np.full(len(match), 1 / len(match))
        w[1:, match] = rng.multinomial(len(match), p, draws)
    return w


def interval(x):
    return np.quantile(x, [0.025, 0.975, 0.025 / PRIMARY, 1 - 0.025 / PRIMARY])


def compare_methods(panel, cap, metric, scores, rivals, primary, *, higher, candidate="flow"):
    """Scores are fractions. Emit percentage points. Positive always favors the DE."""
    costs = np.stack([scores[name] for name in rivals])
    direction = 1 if higher else -1
    idx = np.argmax(direction * costs, axis=0)
    top = costs[idx, np.arange(costs.shape[1])]
    gain = direction * (scores[candidate] - top) * 100
    lo, hi, adj_lo, adj_hi = interval(gain[1:])
    return {
        "panel": panel,
        "cap": cap,
        "metric": metric,
        "candidate": candidate,
        "primary": int(primary),
        "best_static": rivals[idx[0]],
        "candidate_pct": float(scores[candidate][0]) * 100,
        "best_static_pct": float(top[0]) * 100,
        "gain_pp": gain[0],
        "lower": lo,
        "upper": hi,
        "adjusted_lower": adj_lo if primary else "",
        "adjusted_upper": adj_hi if primary else "",
        "best_same_draws": int(np.sum(idx[1:] == idx[0])),
        "pass": int(adj_lo > 0) if primary else "",
    }


def get(path):
    with np.load(path) as a:
        return {name: a[name] for name in a.files}


def ratio(e, d):
    return np.sqrt(e / d)


def attention(caps):
    rows, comparisons = [], []
    for cap in caps:
        target = get(SCORES / f"novel-{cap}-target.npz")
        w = weights(target["strata"], SEED)
        d = w @ target["energy"].sum(axis=0)
        c = w @ target["centered"].sum(axis=0)
        diff = w @ target["differences"]
        scores, centered, pair, per_book = {}, {}, {}, {}
        for method in ("flow", "reference", *MODES, *NOVEL_RIVALS):
            data = get(SCORES / f"novel-{cap}-{method}.npz")
            e = w @ data["error"].sum(axis=0)
            scores[method] = ratio(e, d)
            centered[method] = ratio(e, c)
            pair[method] = ratio(w @ data["differences"], diff)
            per_book[method] = w @ data["error"].T
            for j, book in enumerate(BOOKS):
                rows.append(
                    {
                        "book": book,
                        "cap": cap,
                        "method": method,
                        "rrse_pct": ratio(per_book[method][0, j], target["energy"][j].sum()) * 100,
                        "centered_pct": ratio(per_book[method][0, j], target["centered"][j].sum())
                        * 100,
                        "differences_pct": "",
                    }
                )
            rows.append(
                {
                    "book": "all",
                    "cap": cap,
                    "method": method,
                    "rrse_pct": scores[method][0] * 100,
                    "centered_pct": centered[method][0] * 100,
                    "differences_pct": pair[method][0] * 100,
                }
            )
        for metric, series in (
            ("rrse", scores),
            ("centered", centered),
            ("book_differences", pair),
        ):
            comparisons.append(
                compare_methods(
                    "novels",
                    cap,
                    metric,
                    series,
                    NOVEL_RIVALS,
                    cap == 32768 and metric == "rrse",
                    higher=False,
                )
            )
        per_static = np.min(np.stack([per_book[m] for m in NOVEL_RIVALS]), axis=0).sum(axis=1)
        comparisons.append(
            compare_methods(
                "novels",
                cap,
                "oracle_by_book",
                {"flow": scores["flow"], "per_book": ratio(per_static, d)},
                ["per_book"],
                False,
                higher=False,
            )
        )
        for mode in MODES:
            comparisons.append(
                compare_methods(
                    "novels", cap, f"ablation_{mode}", scores, [mode], False, higher=False
                )
            )
        comparisons.append(
            compare_methods(
                "novels",
                cap,
                "reference",
                scores,
                NOVEL_RIVALS,
                False,
                higher=False,
                candidate="reference",
            )
        )
    return rows, comparisons


def total(a, k):
    return int(np.sum(a[k]))


def fraction(a, k, denom):
    return total(a, k) * 100 / total(a, denom) if total(a, denom) > 0 else ""


def semantic_row(task, cap, method, data):
    return {
        "task": task,
        "cap": cap,
        "method": method,
        "rrse_pct": 100 * ratio(data["error"].sum(), data["energy"].sum())
        if "error" in data
        else "",
        "statements": total(data, "statements"),
        "facts": total(data, "fact_match"),
        "questions": total(data, "questions"),
        "answers": total(data, "correct"),
        "attempts": total(data, "attempts"),
        "same_support": total(data, "same_support"),
        "answer_and_support": total(data, "verified"),
        "answer_pct": fraction(data, "correct", "questions"),
        "verified_pct": fraction(data, "verified", "questions"),
        "negative_given": total(data, "negative"),
        "negative_correct": total(data, "negative_correct"),
        "affirmative_answers": total(data, "yes"),
        "affirmative_correct": total(data, "yes_correct"),
    }


def semantic(rates):
    rows, comparisons = [], []
    for task in TASKS:
        w = weights(np.zeros(200), SEED + task)
        panel = f"task-{task}"
        for method in ("raw", "literal", "prior", "permuted"):
            rows.append(semantic_row(task, 0, method, get(SCORES / f"{panel}-0-{method}.npz")))
        for rate in rates:
            cap = cap_for(task, rate)
            error, acc, support, fact = {}, {}, {}, {}
            for method in ("flow", "reference", "flow_shuffled", *MODES, *SEMANTIC_RIVALS):
                data = get(SCORES / f"{panel}-{cap}-{method}.npz")
                rows.append(semantic_row(task, cap, method, data))
                error[method] = ratio(w @ data["error"], w @ data["energy"])
                acc[method] = (w @ data["correct"]) / (w @ data["questions"])
                support[method] = (w @ data["verified"]) / (w @ data["questions"])
                fact[method] = (w @ data["fact_match"]) / (w @ data["statements"])
            for metric, series, higher in (
                ("rrse", error, False),
                ("answer", acc, True),
                ("verified", support, True),
                ("facts", fact, True),
            ):
                comparisons.append(
                    compare_methods(
                        panel,
                        cap,
                        metric,
                        series,
                        SEMANTIC_RIVALS,
                        rate == 2 and metric in ("rrse", "answer"),
                        higher=higher,
                    )
                )
                if metric in ("rrse", "answer"):
                    local = [name for name in SEMANTIC_RIVALS if name != "shared_vq"]
                    comparisons.append(
                        compare_methods(
                            panel, cap, f"{metric}_local", series, local, False, higher=higher
                        )
                    )
                    comparisons.append(
                        compare_methods(
                            panel,
                            cap,
                            f"{metric}_reference",
                            series,
                            SEMANTIC_RIVALS,
                            False,
                            higher=higher,
                            candidate="reference",
                        )
                    )
                    for mode in (*MODES, "flow_shuffled"):
                        comparisons.append(
                            compare_methods(
                                panel,
                                cap,
                                f"{metric}_ablation_{mode}",
                                series,
                                [mode],
                                False,
                                higher=higher,
                            )
                        )
    return rows, comparisons


def records(caps, rates):
    rows, history, accuracy = [], [], []
    cases = [(f"novel-{b}", c, NOVEL_RIVALS, f"novel-{b}") for c in caps for b in BOOKS]
    cases += [
        (f"task-{t}-test", cap_for(t, r), SEMANTIC_RIVALS, f"task-{t}")
        for r in rates
        for t in TASKS
    ]
    for panel, cap, competitors, stub in cases:
        info = json.loads((SCORES / f"accuracy-{stub}-{cap}.json").read_text())
        accuracy.append(
            {
                key: info.get(key, "")
                for key in (
                    "panel",
                    "cap",
                    "rows",
                    "max_abs",
                    "relative_l2",
                    "changed_facts",
                    "changed_answers",
                )
            }
        )
        for method in ("flow", *competitors):
            row = json.loads(log_path(panel, cap, method).read_text())
            wire = record_path(panel, cap, method).read_bytes()
            r = Payload(wire)
            assert cap == len(wire) and row["used"] == r.used
            s = r.spec
            norm = ""
            if method == "flow":
                norm = float(
                    np.max(np.linalg.norm(r.weights(s.groups, s.m, s.m), ord=2, axis=(1, 2)))
                )
            rows.append(
                {
                    "panel": panel,
                    "cap": cap,
                    "method": method,
                    "used": row["used"],
                    "padding": cap - r.used,
                    "kind": s.kind,
                    "bits": s.bits,
                    "width": s.m,
                    "rank": s.rank,
                    "spectral_norm": norm,
                    "selection_rrse": row["writer_rrse"],
                    "sha256": row["sha256"],
                }
            )
            for trial in row.get("trials", []):
                for event in trial["log"]:
                    history.append(
                        {
                            "panel": panel,
                            "cap": cap,
                            "method": method,
                            "bits": trial["bits"],
                            "width": trial["width"],
                            "lr": row["lr"],
                            "seed": row["seed"],
                            **event,
                        }
                    )
    return rows, history, accuracy


def write(primary=False):
    caps = (32768,) if primary else BOOK_CAPS
    rates = (2,) if primary else PERCENTS
    natural, comparisons = attention(caps)
    meaning, more = semantic(rates)
    recs, optimization, audit = records(caps, rates)
    all_tests = comparisons + more
    main = [r for r in all_tests if r["primary"]]
    if len(main) != PRIMARY:
        raise ValueError("Missing or repeated primary comparisons")
    for label, rows in (
        ("attention", natural),
        ("semantics", meaning),
        ("comparisons", all_tests),
        ("primary", main),
        ("records", recs),
        ("optimization", optimization),
        ("numerics", audit),
    ):
        save_csv((OUTPUT if not primary else CACHE / "early") / f"{label}.csv", rows)
    for r in main:
        print(
            r["panel"],
            r["metric"],
            r["best_static"],
            *(
                round(r[k], 4)
                for k in (
                    "candidate_pct",
                    "best_static_pct",
                    "gain_pp",
                    "adjusted_lower",
                    "adjusted_upper",
                )
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--primary-only", action="store_true")
    write(p.parse_args().primary_only)
