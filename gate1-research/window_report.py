"""Source-paired results for joint-context experiments. Fixed nine primary outcomes."""

import json
from collections import Counter

import numpy as np
from window_data import TASKS
from window_score import CAP, PACKETS, ROOT, SPANS, STORE, TOTAL, freeze
from window_static import MODES
from window_wire import METHODS, PROFILES

from common import save_csv, save_json, verify
from grade import weights

DRAWS = 10000
PRIMARY = 9
SEED = 530919
SOURCES = ("original", "edited")
TASK = ("composition", "transfer", "polarity")
SELECTED = tuple(m for m in METHODS if m != "ode")
RIVALS = (*MODES, *SELECTED, *(m + "_" + p for m in SELECTED for p in PROFILES))
NAMES = (
    "teacher",
    "projection",
    "reference",
    *MODES,
    *METHODS,
    *(m + "_" + p for m in METHODS for p in PROFILES),
)


def resolve(s, name):
    return s["results"][s["chosen"].get(name, name)]


def ratio(draws, x, y, root=False):
    a = draws @ np.asarray(x, float)
    b = draws @ np.asarray(y, float)
    assert (b > 0).all()
    return 100 * (np.sqrt(a / b) if root else a / b)


def diff(scores, compare, sign):
    x = np.array([scores[key] for key in compare])
    indices = (sign * x).argmax(0)
    top = x[indices, np.arange(x.shape[1])]
    evo = scores["ode"]
    v = sign * (evo - top)
    left, right, a, b = np.quantile(v[1:], [0.025, 0.975, 0.025 / PRIMARY, 1 - 0.025 / PRIMARY])
    return dict(
        rival=compare[indices[0]],
        score=evo[0],
        best=top[0],
        gain=v[0],
        lo=left,
        hi=right,
        simultaneous_lo=a,
        simultaneous_hi=b,
        passes=int(a > 0),
    )


def validate(samples):
    for i, doc in enumerate(samples):
        for v in SOURCES:
            s = doc[v]
            assert set(s["chosen"]) == set(METHODS)
            assert len(s["results"]) == len(NAMES) - len(METHODS)
            payload = {}
            for name, r in s["results"].items():
                if "sha256" not in r:
                    continue
                wire = verify(PACKETS / f"{i:02}" / v / name, r["sha256"]).read_bytes()
                assert len(wire) == CAP and not any(wire[CAP - r["padding"] :])
                if "events" in r:
                    total = sum(r["events"]) + sum(
                        r[k] for k in ("header", "locations", "residual", "patch", "padding")
                    )
                    assert payload.setdefault(r["profile"], wire[32:]) == wire[32:]
                    assert r["selected"] == (s["chosen"][r["method"]] == name)
                    assert r["adjusted"] >= 0
                else:
                    total = r["header"] + r["body"] + r["padding"]
                assert total == CAP
            assert len(payload) == 3
            for m in METHODS:
                assert resolve(s, m)["loss"] == min(
                    resolve(s, m + "_" + p)["loss"] for p in PROFILES
                )


def statistics(samples):
    w = weights(np.zeros(len(samples)), SEED, draws=DRAWS)
    scores = {}
    results = []
    contrasts = []
    costs = []
    paid = []
    selectors = []
    checked = {}
    for name in NAMES:
        metrics = scores[name] = {}
        for v in SOURCES:
            vals = [resolve(s[v], name) for s in samples]

            def col(k, vals=vals):
                return np.array([s[k] for s in vals])

            state = metrics[v + "_rrse"] = ratio(w, col("sse"), col("energy"), True)
            centered = metrics[v + "_centered"] = ratio(w, col("sse"), col("center"), True)
            word = metrics[v + "_words"] = ratio(w, col("clauses"), col("rows"))
            out = dict(
                method=name,
                version=v,
                rrse=state[0],
                centered=centered[0],
                literal_pct=word[0],
                **{
                    k: int(col(k).sum())
                    for k in ("rows", "facts", "clauses", "denials", "retained", "inserted")
                },
            )
            if v == "original":
                qa = col("bench")
                suffix = col("suffix").sum(0)
                den = len(samples) * 320
                for j, task in enumerate(TASK):
                    metrics[task] = 100 * (w @ qa[:, j, 1]) / (320 * w.sum(1))
                    for f, count in zip(
                        ("answers", "strict", "abstain"), qa[:, j, :].sum(0), strict=True
                    ):
                        out[f"{task}_{f}"] = int(count)
                metrics["verified_all"] = 100 * (w @ qa[:, :, 1].sum(1)) / (960 * w.sum(1))
                out.update(
                    strict=int(qa[:, :, 1].sum()), answers=int(qa[:, :, 0].sum()), questions=den * 3
                )
                for label, row in zip(SPANS, suffix, strict=True):
                    for tag, count in zip(("short", "literal", "verified"), row, strict=True):
                        out[f"{tag}{label}"] = int(count)
            results.append(out)
            if "ref_error" in vals[0]:
                checked[v] = dict(
                    maximum=float(col("ref_error").max()),
                    facts=int(col("ref_facts").sum()),
                    clauses=int(col("ref_clauses").sum()),
                )
            if "sha256" in vals[0]:
                info = dict(
                    method=name,
                    version=v,
                    documents=len(vals),
                    cap=CAP,
                    encode_s=np.mean([s[v]["encoder_s"] for s in samples]),
                    source_bytes=sum(s[v]["source_bytes"] for s in samples),
                )
                for k in ("read_s", "solve_s", "fit_s", "wall_s", "reader_peak", "writer_peak"):
                    info[k] = (np.max if "peak" in k else np.mean)(col(k))
                if name in METHODS:
                    info.update(
                        adjustments=int(col("adjusted").sum()), overflows=int(col("empty").sum())
                    )
                    selectors.append(
                        dict(
                            method=name,
                            version=v,
                            **{p: Counter(col("profile"))[p] for p in PROFILES},
                        )
                    )
                else:
                    info.update(adjustments="", overflows="")
                costs.append(info)
                if name == "ode":
                    for i, r in enumerate(vals):
                        paid.append(
                            dict(
                                source=i,
                                version=v,
                                profile=r["profile"],
                                header=r["header"],
                                **{
                                    f"task{t}": size
                                    for t, size in zip(TASKS, r["events"], strict=True)
                                },
                                **{
                                    tag: r[tag]
                                    for tag in (
                                        "patch",
                                        "locations",
                                        "residual",
                                        "padding",
                                        "empty",
                                        "overflow",
                                    )
                                },
                            )
                        )
        tag = "chosen" if name in METHODS else "fixed"
        data = [resolve(s["edited"], name)[tag] for s in samples]
        both = np.array([a["pairs"] for a in data])
        row = dict(
            method=name,
            questions=192 * len(samples),
            strict=int(both[:, :, 1].sum()),
            both=int(both[:, :, 0].sum()),
        )
        for j, task in enumerate(TASK):
            metrics[task + "_pair"] = 100 * (w @ both[:, j, 1]) / (w.sum(1) * 64)
            row[task] = int(both[:, j, 1].sum())
        metrics["pairs_all"] = 100 * (w @ both[:, :, 1].sum(1)) / (w.sum(1) * 192)
        for reg in ("neighbor", "word_changed", "distant"):
            sse = [a[reg]["sse"] for a in data]
            energy = [a[reg]["energy"] for a in data]
            row[reg + "_n"] = sum(a[reg]["rows"] for a in data)
            row[reg + "_sse"] = sum(sse)
            row[reg + "_energy"] = sum(energy)
            if min(energy) > 0 and reg != "distant":
                r = metrics[reg] = ratio(w, sse, energy, True)
                row[reg + "_rrse"] = r[0]
        contrasts.append(row)
    comp = []
    tests = {"original_rrse", "edited_rrse", "neighbor", *TASK, *(t + "_pair" for t in TASK)}
    for metric in scores["ode"]:
        higher = not metric.endswith(("rrse", "centered")) and metric not in (
            "neighbor",
            "word_changed",
        )
        candidates = {m: a[metric] for m, a in scores.items()}
        for panel, rivals in [
            ("all", RIVALS),
            ("selected", (*SELECTED, *MODES)),
            ("events", ["mean"]),
            ("point", ["point"]),
            ("frozen", ["frozen"]),
            ("deep", ["deep"]),
            ("reference", ["reference"]),
        ]:
            main = panel == "all" and metric in tests
            stats = diff(candidates, rivals, 1 if higher else -1)
            if not main:
                stats.update(simultaneous_lo="", simultaneous_hi="", passes="")
            comp.append(dict(metric=metric, panel=panel, primary=int(main), **stats))
    assert sum(x["primary"] for x in comp) == 9
    return dict(
        scores=results,
        changes=contrasts,
        comparisons=comp,
        costs=costs,
        budgets=paid,
        selectors=selectors,
    ), checked


def main():
    freeze()
    samples = [json.loads((STORE / f"{i:02}.json").read_text()) for i in range(TOTAL)]
    validate(samples)
    tables, checked = statistics(samples)
    for k, data in tables.items():
        save_csv(ROOT / f"window-{k}.csv", data)
    save_json(ROOT / "window-reference.json", checked)
    for r in tables["comparisons"]:
        if r["primary"]:
            print(
                r["metric"],
                r["rival"],
                *[round(r[k], 4) for k in ("score", "best", "gain", "lo", "hi")],
            )
    print("reference", checked)


if __name__ == "__main__":
    main()
