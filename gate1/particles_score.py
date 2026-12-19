"""Independent Gate 1 scoring for all-site contextual statement readers."""

import argparse
import json

import numpy as np
import particles_mlx
from budget import cap_for
from common import OUTPUT, TASKS, save_csv, save_json, verify
from evaluate import SCORES, group_semantic, packed, predict, score_facts
from grade import SEED, get, ratio, semantic_row, weights
from hidden import READER, trajectory_path
from interpreter import decode
from modulation_score import checked, control_methods
from pairs import SCENES, TOPICS, generate
from pairs_fit import paired_panel
from pairs_score import RIVALS, pair_statistics
from particles import MODES, read
from particles_audit import audit
from particles_fit import METHODS
from separate import run
from static import rrse
from stories import group_ids, parse, questions, text

CANDIDATE = METHODS[0]
DIRECT = METHODS[-1]
INTERVENTIONS = tuple("particle_" + x for x in MODES[1:])
REFERENCE = "particle_reference"
MODELS = (*METHODS, REFERENCE, *INTERVENTIONS)
FAMILY = 18
WORK = SCORES / "particles"


def contrast(panel, cap, metric, series, groups, *, higher, principal=False):
    """Reselect the most competitive named alternative per draw."""
    output = []
    sign = 1 if higher else -1
    for label, rivals in groups.items():
        scores = np.stack([series[k] for k in rivals])
        idx = (sign * scores).argmax(axis=0)
        best = scores[idx, np.arange(len(idx))]
        gain = sign * 100 * (series[CANDIDATE] - best)
        lo, hi = np.quantile(gain[1:], [0.025, 0.975])
        low, high = np.quantile(gain[1:], [0.025 / FAMILY, 1 - 0.025 / FAMILY])
        gated = principal and label in ("refit", "static")
        output.append(
            {
                "panel": panel,
                "cap": cap,
                "metric": metric,
                "group": label,
                "rival": rivals[idx[0]],
                "selected_draws": int(np.sum(idx[1:] == idx[0])),
                "candidate_pct": series[CANDIDATE][0] * 100,
                "rival_pct": best[0] * 100,
                "gain_pp": gain[0],
                "lower": lo,
                "upper": hi,
                "principal": int(gated),
                "adjusted_lower": low if gated else "",
                "adjusted_upper": high if gated else "",
                "pass": int(low > 0) if gated else "",
            }
        )
    return output


def groups(other):
    return {
        "refit": METHODS[1:],
        "static": (*other, DIRECT),
        "scheduled": [METHODS[1]],
        "frozen": [METHODS[2]],
        "direct": [DIRECT],
        "same_fixed": ["particle_fixed"],
        "same_schedule": ["particle_schedule"],
        "same_identity": ["particle_identity"],
        "permuted": ["particle_permuted"],
    }


def restore(panel, cap, method, decoder, qs, target):
    wire, detail = checked(panel, cap, method)
    s, _ = read(wire)
    if "particle_" + s.kind != method or s.used != detail["used"]:
        raise ValueError("Inconsistent attention metadata")
    z, answers, files = run(
        wire,
        "particles_mlx.py",
        extra=("particles.py",),
        decoder=decoder,
        requests=[(q.question, q.prefix) for q in qs],
    )
    if z.shape != target.shape or predict(decode(z, decoder), qs) != answers:
        raise ArithmeticError("Reader disagreement")
    np.testing.assert_allclose(rrse(target, z), detail["writer_rrse"], atol=2e-6)
    yield method, z, answers
    if method == CANDIDATE:
        for mode in MODES[1:]:
            alt = particles_mlx.solve(wire, mode=mode)[0]
            yield "particle_" + mode, alt, predict(decode(alt, decoder), qs)
        ref, values = audit(wire, z)
        ref_answers = predict(decode(ref, decoder), qs)
        values.update(
            {
                "panel": panel,
                "inputs": " ".join(files),
                "changed_answers": sum(
                    a.answer != b.answer for a, b in zip(answers, ref_answers, strict=True)
                ),
                "changed_facts": sum(
                    a != b for a, b in zip(decode(z, decoder), decode(ref, decoder), strict=True)
                ),
            }
        )
        save_json(WORK / f"check-{panel}.json", values)
        yield REFERENCE, ref, ref_answers
    print("restored", panel, method, flush=True)


def decoder():
    info = json.loads((OUTPUT / "shared.json").read_text())
    return np.load(verify(READER, info[READER.name]["sha256"]))


def tasks(t, methods):
    name = f"task-{t}-test"
    cap = cap_for(t, 2)
    info = json.loads((OUTPUT / "states-test.json").read_text())
    target = np.load(verify(trajectory_path(t, "test"), info[str(t)]["sha256"]))
    ids = group_ids(t, "test")
    truth = list(map(parse, text(t, "test")))
    qs = questions(t, "test")
    head = decoder()
    for method in methods:
        flag = REFERENCE if method == CANDIDATE else method
        if (SCORES / f"task-{t}-{cap}-{flag}.npz").exists():
            continue
        for key, z, pred in restore(name, cap, method, head, qs, target):
            tables = group_semantic(z, target, ids, decode(z, head), truth, qs, pred)
            packed(SCORES / f"task-{t}-{cap}-{key}.npz", **tables)


def paired(side, methods):
    docs, query = generate()
    p, cap = paired_panel(side)
    head = decoder()
    y = p.y[0]
    qs = query[side]
    truth = list(map(parse, docs[side]))
    for method in methods:
        flag = REFERENCE if method == CANDIDATE else method
        if (SCORES / f"{p.name}-{flag}.npz").exists():
            continue
        for key, z, pred in restore(p.name, cap, method, head, qs, y):
            grades = score_facts(decode(z, head), truth, qs, pred)
            packed(
                SCORES / f"{p.name}-{key}.npz",
                error=((z - y) ** 2).reshape(SCENES, -1).sum(axis=1),
                energy=(y * y).reshape(SCENES, -1).sum(axis=1),
                grades=grades.reshape(SCENES, 6, 4),
                predictions=np.array([r.answer for r in pred]).reshape(SCENES, 6),
            )


def task_rows(t):
    cap = cap_for(t, 2)
    rows, tests = [], []
    w = weights(np.zeros(200), SEED + t)
    scores = {k: {} for k in ("rrse", "answer", "strict", "facts")}
    for m in (*MODELS, "flow", *control_methods(t)):
        y = get(SCORES / f"task-{t}-{cap}-{m}.npz")
        scores["rrse"][m] = ratio(w @ y["error"], w @ y["energy"])
        scores["answer"][m] = (w @ y["correct"]) / (w @ y["questions"])
        scores["strict"][m] = (w @ y["verified"]) / (w @ y["questions"])
        scores["facts"][m] = (w @ y["fact_match"]) / (w @ y["statements"])
        rows.append(semantic_row(t, cap, m, y))
    for metric, series in scores.items():
        tests.extend(
            contrast(
                f"task-{t}",
                cap,
                metric,
                series,
                groups(control_methods(t)),
                higher=metric != "rrse",
                principal=metric in ("rrse", "answer"),
            )
        )
    return rows, tests


def paired_rows():
    w = weights(np.zeros(SCENES), 74592)
    cap = json.loads((OUTPUT / "paired-inputs.json").read_text())["cap"]
    rows, tests, summary = [], [], {"rrse": {}}
    for method in (*MODELS, "flow", *RIVALS):
        a, b = [get(SCORES / f"paired-{i}-{method}.npz") for i in range(2)]
        stat = pair_statistics(a, b)
        err = ratio(w @ (a["error"] + b["error"]), w @ (a["energy"] + b["energy"]))
        summary["rrse"][method] = err
        for topic in ("all", "roles", "negation", "composition"):
            keep = np.ones(6, dtype=bool) if topic == "all" else np.array(TOPICS) == topic
            n = int(keep.sum() * SCENES)
            item = {
                "method": method,
                "category": topic,
                "question_pairs": n,
                "rrse_pct": err[0] * 100 if topic == "all" else "",
            }
            for k, vals in stat.items():
                samples = w @ vals[:, keep].sum(axis=1) / n
                summary.setdefault(f"{topic}_{k}", {})[method] = samples
                denominator = n * 2 if k in ("accuracy", "strict") else n
                item[k + "_pct"] = samples[0] * 100
                item[k + "_count"] = round(samples[0] * denominator)
            rows.append(item)
    for metric, series in summary.items():
        if not metric.endswith("_changed"):
            tests.extend(
                contrast(
                    "paired",
                    cap,
                    metric,
                    series,
                    groups(RIVALS),
                    higher=metric != "rrse",
                    principal=metric == "all_both_strict",
                )
            )
    return rows, tests


def manifest(entries):
    rows, trace = [], []
    for name, cap in entries:
        for m in METHODS:
            data, item = checked(name, cap, m)
            s, _ = read(data)
            rows.append(
                {
                    "panel": name,
                    "method": m,
                    "cap": len(data),
                    "useful": s.used,
                    "positions": s.n,
                    "channels": s.a,
                    "p": s.p,
                    "d": s.d,
                    "bits": s.bits,
                    "sha256": item["sha256"],
                }
            )
            for trial in item["trials"]:
                for t in trial["trace"]:
                    trace.append(
                        {
                            "panel": name,
                            "method": m,
                            **{k: trial[k] for k in ("bits", "p", "batch", "used")},
                            **t,
                        }
                    )
    return rows, trace


def report():
    rows, tests = [], []
    for t in TASKS:
        items, out = task_rows(t)
        rows.extend(items)
        tests.extend(out)
    pair, extra = paired_rows()
    tests.extend(extra)
    cap = json.loads((OUTPUT / "paired-inputs.json").read_text())["cap"]
    panels = [(f"task-{t}-test", cap_for(t, 2)) for t in TASKS] + [
        (f"paired-{i}", cap) for i in range(2)
    ]
    checks = [json.loads((WORK / f"check-{name}.json").read_text()) for name, _ in panels]
    records, trace = manifest(panels)
    assert sum(row["principal"] for row in tests) == 14
    for label, table in [
        ("statements", rows),
        ("pairs", pair),
        ("comparisons", tests),
        ("diagnostics", checks),
        ("records", records),
        ("traces", trace),
    ]:
        save_csv(OUTPUT / f"particle-{label}.csv", table)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--tasks", nargs="*", type=int, choices=TASKS, default=TASKS)
    q.add_argument("--sides", nargs="*", type=int, choices=(0, 1), default=(0, 1))
    q.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    q.add_argument("--report", action="store_true")
    args = q.parse_args()
    for t in args.tasks:
        tasks(t, args.methods)
    for side in args.sides:
        paired(side, args.methods)
    if args.report:
        report()
