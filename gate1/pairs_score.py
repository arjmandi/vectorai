"""Grade a matched pair only after both writers have been fixed."""

import argparse
import json

import numpy as np
import separate
from accuracy import compare, high_accuracy
from common import OUTPUT, save_csv, save_json, verify
from evaluate import SCORES, packed, predict, score_facts
from grade import compare_methods, get, ratio, weights
from hidden import READER
from interpreter import decode
from isolation import isolated
from modulated import LOSSES
from modulation_fit import method_name, models
from modulation_score import checked, restored
from pairs import SCENES, TOPICS, generate
from pairs_fit import BANK, CLASSIC, NETWORKS, paired_panel
from stories import parse

BASE = (*CLASSIC, *NETWORKS)
RIVALS = (*CLASSIC, "tanh", "sine", *(method_name("static", o) for o in LOSSES))
FIELDS = ("accuracy", "strict", "both", "both_strict", "changed")


def base_read(name, cap, method, decoder, qs):
    wire, _ = checked(name, cap, method)
    requests = [(q.question, q.prefix) for q in qs]
    kwargs = {"decoder": decoder, "requests": requests}
    if method == "priority_local":
        z, pred, _ = separate.run(wire, "partition_local.py", extra=("partition.py",), **kwargs)
    elif method == "radix":
        info = json.loads((OUTPUT / "paired-shared.json").read_text())
        table = np.load(verify(BANK, info["sha256"]))
        z, pred, _ = separate.run(
            wire, "partition.py", public={f"task0_{len(table)}": table}, **kwargs
        )
    else:
        z, pred, _ = isolated(wire, **kwargs)
    assert pred == predict(decode(z, decoder), qs)
    result = {method: (z, pred)}
    if method == "flow":
        ref = high_accuracy(wire)
        ref_pred = predict(decode(ref, decoder), qs)
        audit = compare(z, ref)
        audit.update(
            {
                "panel": name,
                "changed_answers": sum(
                    a.answer != b.answer for a, b in zip(pred, ref_pred, strict=True)
                ),
            }
        )
        save_json(OUTPUT / f"{name}-flow-audit.json", audit)
        result["flow_reference"] = (ref, ref_pred)
    return result


def pack_side(side, methods):
    docs, query = generate()
    p, cap = paired_panel(side)
    y = p.y[0]
    decoder = np.load(READER)
    qs = query[side]
    truth = list(map(parse, docs[side]))

    def save(label, z, pred):
        assert len(z) == len(y) and len(pred) == len(qs)
        metric = score_facts(decode(z, decoder), truth, qs, pred)
        packed(
            SCORES / f"{p.name}-{label}.npz",
            error=((z - y) ** 2).reshape(SCENES, -1).sum(axis=1),
            energy=(y * y).reshape(SCENES, -1).sum(axis=1),
            grades=metric.reshape(SCENES, 6, 4),
            predictions=np.array([r.answer for r in pred]).reshape(SCENES, 6),
        )

    if "base" in methods:
        save("raw", y, predict(decode(y, decoder), qs))
        for method in BASE:
            for label, (z, pred) in base_read(p.name, cap, method, decoder, qs).items():
                save(label, z, pred)
    for k, obj, _ in models():
        if k not in methods:
            continue
        results, _ = restored(p.name, cap, decoder, qs, k, obj, intervene=False)
        for label, (z, pred) in results.items():
            save(label, z, pred)
    print("restored", side, methods, flush=True)


def pair_statistics(a, b):
    if a["grades"].shape != (SCENES, 6, 4) or b["grades"].shape != a["grades"].shape:
        raise ValueError("Missing or repeated question pairs")
    x, y = a["grades"], b["grades"]
    return {
        "accuracy": (x[:, :, 0] + y[:, :, 0]) / 2,
        "strict": (x[:, :, 3] + y[:, :, 3]) / 2,
        "both": x[:, :, 0] * y[:, :, 0],
        "both_strict": x[:, :, 3] * y[:, :, 3],
        "changed": (a["predictions"] != b["predictions"]).astype(float),
    }


def describe():
    w = weights(np.zeros(SCENES), 74592)
    cap = json.loads((OUTPUT / "paired-inputs.json").read_text())["cap"]
    all_methods = [
        "raw",
        *BASE,
        "flow_reference",
        *(m for _, _, m in models()),
        *(method_name("dynamic", o) + "_reference" for o in LOSSES),
    ]
    record_rows = []
    rows, comparisons = [], []
    summary = {"rrse": {}}
    for method in all_methods:
        a, b = [get(SCORES / f"paired-{i}-{method}.npz") for i in range(2)]
        if method != "raw" and not method.endswith("_reference"):
            for side in range(2):
                _, detail = checked(f"paired-{side}", cap, method)
                record_rows.append(
                    {k: detail[k] for k in ("panel", "method", "cap", "used", "sha256")}
                )
        statistics = pair_statistics(a, b)
        err = ratio(w @ (a["error"] + b["error"]), w @ (a["energy"] + b["energy"]))
        summary["rrse"][method] = err
        for topic in ("all", "roles", "negation", "composition"):
            keep = np.ones(6, dtype=bool) if topic == "all" else np.array(TOPICS) == topic
            n = int(keep.sum() * SCENES)
            record = {
                "method": method,
                "category": topic,
                "question_pairs": n,
                "rrse_pct": err[0] * 100 if topic == "all" else "",
            }
            for key, vals in statistics.items():
                samples = w @ vals[:, keep].sum(axis=1)
                samples /= n
                summary.setdefault(f"{topic}_{key}", {})[method] = samples
                record[key + "_pct"] = samples[0] * 100
                denominator = n * 2 if key in ("accuracy", "strict") else n
                record[key + "_count"] = round(samples[0] * denominator)
            rows.append(record)
    for metric, series in summary.items():
        if metric.endswith("_changed"):
            continue
        for dyn in ("flow", *(method_name("dynamic", o) for o in LOSSES)):
            controls = [("strongest", RIVALS)]
            if dyn != "flow":
                controls.extend(
                    [("matching", [dyn.replace("_dynamic_", "_static_")]), ("first", ["flow"])]
                )
            for label, rivals in controls:
                comparisons.append(
                    compare_methods(
                        "paired",
                        cap,
                        f"{metric}_{label}",
                        series,
                        rivals,
                        False,
                        higher=metric != "rrse",
                        candidate=dyn,
                    )
                )
    save_csv(OUTPUT / "paired-scores.csv", rows)
    save_csv(OUTPUT / "paired-comparisons.csv", comparisons)
    save_csv(OUTPUT / "paired-records.csv", record_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--methods",
        nargs="*",
        choices=("base", "dynamic", "static"),
        default=("base", "dynamic", "static"),
    )
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if args.methods:
        for i in range(2):
            pack_side(i, args.methods)
    if args.report:
        describe()
