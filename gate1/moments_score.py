"""Attention, derivative controls and transfer probes. No writer updates."""

import argparse
import json

import numpy as np
from accuracy import compare
from alternate import ALTERNATE
from common import BOOKS, OUTPUT, save_csv, save_json, verify
from directions import STRENGTHS, inputs
from directions import targets as extra_targets
from evaluate import NOVEL_RIVALS, SCORES, grouped_ssq, packed, paired_ssq
from fit import log_path, record_path
from grade import SEED, compare_methods, get, ratio, weights
from isolation import isolated
from moments import CAP, KINDS, solve
from novels import evaluation, targets
from separate import run

ADDED = ("kv6", *ALTERNATE, *KINDS)
STATIC = (*NOVEL_RIVALS, "kv6", *ALTERNATE, *KINDS[1:])
SETS = ("questions", *STRENGTHS)
OUT = SCORES / "moments"


def wire_for(b, method):
    name = f"novel-{b}"
    info = json.loads(log_path(name, CAP, method).read_text())
    wire = verify(record_path(name, CAP, method), info["sha256"]).read_bytes()
    if len(wire) != CAP or info["method"] != method or info["panel"] != name:
        raise ValueError("Mismatched record")
    return wire


def archive(label, method):
    if label == "questions" and method in (*NOVEL_RIVALS, "flow", "target"):
        return SCORES / f"novel-{CAP}-{method}.npz"
    return OUT / f"{label}-{method}.npz"


def sample(label):
    if label == "questions":
        return (*evaluation(), [targets(b, "test") for b in BOOKS])
    x, starts, strata = inputs()
    return STRENGTHS[label] * x, starts, strata, [extra_targets(b, label) for b in BOOKS]


def evaluate(label, methods):
    q, starts, strata, yy = sample(label)
    if label != "questions":
        mean = [targets(b, "train").mean(axis=0) for b in BOOKS]
        packed(
            archive(label, "target"),
            strata=strata,
            energy=np.stack([grouped_ssq(y, starts) for y in yy]),
            centered=np.stack([grouped_ssq(y - c, starts) for y, c in zip(yy, mean, strict=True)]),
            differences=paired_ssq(yy, starts),
        )
    for method in methods:
        if archive(label, method).exists():
            continue
        residuals = {}
        for book, y in zip(BOOKS, yy, strict=True):
            wire = wire_for(book, method)
            if method in KINDS:
                pred, _, _ = run(wire, "moments.py", q=q)
                if method == "closure":
                    for test, key in (
                        ({"feedback": False}, "no_return"),
                        ({"reference": True}, "accurate"),
                    ):
                        z = np.concatenate(
                            [solve(wire, q[j : j + 384], **test) for j in range(0, len(q), 384)]
                        )
                        residuals.setdefault(key, []).append(z - y)
                        if key == "accurate":
                            audit = compare(pred, z)
                            audit.update({"sample": label, "book": book, "rows": len(z)})
                            save_json(OUT / f"check-{label}-{book}.json", audit)
            else:
                pred, _, _ = isolated(wire, q=q)
            if pred.shape != y.shape:
                raise ArithmeticError("Incomplete trajectory")
            residuals.setdefault(method, []).append(pred - y)
        for key, items in residuals.items():
            packed(
                archive(label, key),
                error=np.stack([grouped_ssq(t, starts) for t in items]),
                differences=paired_ssq(items, starts),
            )
        print("restored", label, method, flush=True)


def report():
    rows, tests, audit, records, search, alternating = [], [], [], [], [], []
    for label in SETS:
        y = get(archive(label, "target"))
        w = weights(y["strata"], SEED if label == "questions" else 66203)
        energy = w @ y["energy"].sum(axis=0)
        center = w @ y["centered"].sum(axis=0)
        pair = w @ y["differences"]
        s = {"rrse": {}, "centered": {}, "book_differences": {}}
        per_book = {}
        for method in ("closure", "accurate", "no_return", "flow", *STATIC):
            err = get(archive(label, method))
            residual = w @ err["error"].sum(axis=0)
            s["rrse"][method] = ratio(residual, energy)
            s["centered"][method] = ratio(residual, center)
            s["book_differences"][method] = ratio(w @ err["differences"], pair)
            per_book[method] = w @ err["error"].T
            record = {
                "sample": label,
                "method": method,
                **{k + "_pct": v[method][0] * 100 for k, v in s.items()},
            }
            record.update(
                {
                    f"book_{b}_pct": 100 * ratio(per_book[method][0, j], y["energy"][j].sum())
                    for j, b in enumerate(BOOKS)
                }
            )
            rows.append(record)
        for key, series in s.items():
            for control, names in (
                ("strongest", STATIC),
                ("direct", KINDS[1:]),
                ("ring", ["flow"]),
                ("feedback", ["no_return"]),
                ("earlier", NOVEL_RIVALS),
                ("kv", ["kv", "kv6", *ALTERNATE]),
            ):
                tests.append(
                    compare_methods(
                        label,
                        CAP,
                        f"{key}_{control}",
                        series,
                        names,
                        False,
                        higher=False,
                        candidate="closure",
                    )
                )
            tests.append(
                compare_methods(
                    label,
                    CAP,
                    f"{key}_reference",
                    series,
                    STATIC,
                    False,
                    higher=False,
                    candidate="accurate",
                )
            )
        ideal = np.min(np.stack([per_book[m] for m in STATIC]), axis=0).sum(axis=1)
        tests.append(
            compare_methods(
                label,
                CAP,
                "oracle_by_book",
                {
                    "flow": s["rrse"]["closure"],
                    "closure": s["rrse"]["closure"],
                    "oracle": ratio(ideal, energy),
                },
                ["oracle"],
                False,
                higher=False,
                candidate="closure",
            )
        )
        for b in BOOKS:
            audit.append(json.loads((OUT / f"check-{label}-{b}.json").read_text()))
    for book in BOOKS:
        for method in ADDED:
            item = json.loads(log_path(f"novel-{book}", CAP, method).read_text())
            rec = {
                k: item[k]
                for k in (
                    "panel",
                    "method",
                    "cap",
                    "used",
                    "bits",
                    "width",
                    "writer_rrse",
                    "sha256",
                )
            }
            records.append(rec)
            for trial in item.get("trials", []):
                for event in trial["log"]:
                    search.append(
                        {
                            "book": book,
                            "method": method,
                            "width": trial["width"],
                            "bits": trial["bits"],
                            "rate": trial["rate"],
                            **event,
                        }
                    )
            for head, log in enumerate(item.get("logs", [])):
                selection = min(log, key=lambda t: t["validation_sse"])
                alternating.append(
                    {
                        "book": book,
                        "method": method,
                        "origin": item["origin"],
                        "head": head,
                        "iteration_count": sum(t.get("iterations", 0) for t in log),
                        "selected_round": selection["round"],
                        "initial_validation_sse": log[0]["validation_sse"],
                        "selected_validation_sse": selection["validation_sse"],
                    }
                )
    for name, data in (
        ("scores", rows),
        ("comparisons", tests),
        ("audit", audit),
        ("records", records),
        ("traces", search),
        ("alternation", alternating),
    ):
        save_csv(OUTPUT / f"moments-{name}.csv", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", nargs="*", choices=SETS, default=SETS)
    p.add_argument(
        "--methods",
        nargs="*",
        choices=("flow", "closure", *STATIC),
        default=("flow", *NOVEL_RIVALS, *ADDED),
    )
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    for label in args.samples:
        evaluate(label, args.methods)
    if args.report:
        report()
