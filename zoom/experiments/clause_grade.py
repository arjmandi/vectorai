"""Freeze the finite-menu choices before opening labels. Pair entire documents."""

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from experiments.clause_calibrate import DEST, MODELS, inputs, outfile
from experiments.clause_inference import write
from src.clause_data import CACHE, RESULTS, read
from src.clause_metric import evaluate
from src.clause_sampling import estimate
from src.show_evidence import MAIN

READERS = (*MODELS, "mix_selected", "mix_half")
LOCK = DEST / "grade.json"


def record():
    def sha(path):
        with open(path, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    selections = {}
    for model in READERS:
        file = DEST / f"{model}.json"
        q = json.loads(file.read_bytes())
        panel = json.loads((DEST / f"{model}-views.json").read_bytes())
        if set(panel.keys()) != {"word", "span"}:
            raise ValueError("Both decision families are required")
        selections[model] = dict(
            digest=sha(file),
            view=panel,
            calibration=q["calibration"],
            evidence=q["evidence"],
            decision=q["decision"],
            association=q["association"],
        )
    with open(RESULTS / "clause_shared.csv") as f:
        layers = [v for v in csv.DictReader(f) if int(v["depth"]) == 12]
    if len(layers) != 10:
        raise ValueError("Wait for ten full epochs")
    epochs = json.loads((CACHE / "shared-epochs.json").read_bytes())
    for key in ("mean", "map"):
        if epochs[key] != int(max(layers, key=lambda v, k=key: float(v[k]))["epoch"]):
            raise ValueError("Checkpoint does not agree with development results")
    if selections["external"]["calibration"] != "scale":
        raise ValueError("A partial external menu requires independent span calibration")
    return dict(
        metrics=["map", "p80", "acc", "c", "e"],
        resample="document",
        replicates=5000,
        seed=83,
        primary="shared",
        policy=MAIN,
        comparators=["independent", selections["shared"]["view"]["word"]["direct"]],
        joint_comparators=[
            "separable",
            "chain_reverse",
            selections["shared"]["view"]["word"]["direct"],
        ],
        menu=selections,
        epochs=epochs,
        exits=json.loads((DEST / "exits.json").read_bytes()),
        checkpoints={k: sha(CACHE / f"shared-{k}.safetensors") for k in ("mean", "map")},
        lexical={k: sha(CACHE / k) for k in ("lexical.npz", "lexical.json.gz")},
    )


def lock(mode):
    current = record()
    if mode == "lock" and not LOCK.exists():
        temp = Path(str(LOCK) + ".part")
        temp.write_text(json.dumps(current, indent=2, sort_keys=True, allow_nan=False) + "\n")
        temp.replace(LOCK)
    if json.loads(LOCK.read_bytes()) != current:
        raise ValueError("Changes to locked predictors or decision thresholds")
    print("verified", current["epochs"], current["comparators"], current["exits"], flush=True)


def grades(stage, models):
    pilot = stage == "pilot"
    if stage == "test":
        lock("check")
    if stage not in ("pilot", "test", "dev"):
        raise ValueError(stage)
    tag = "dev" if pilot else stage
    book = read(tag)
    truth = book.marks(release=stage == "test")
    draw = np.random.default_rng(83).multinomial(
        len(book), np.full(len(book), 1 / len(book)), size=5000
    )
    idx = np.vstack([np.ones((1, len(book)), int), draw])
    panel = []
    intervals = []
    paired = []
    reports = {}
    by_topic = []
    for model in models:
        x = inputs(book, model)
        with np.load(outfile(model, tag)) as f:
            calibrated = dict(f)
        rows = [("raw", x.score, x.guess), ("selected", calibrated["score"], calibrated["guess"])]
        if model == "external":
            with np.load(CACHE / f"external-{tag}.npz") as f:
                rows.append(("public", f["score"], f["probs"].argmax(-1)))
        if model == "lexical":
            with np.load(CACHE / f"lexical-{tag}.npz") as f:
                rows.append(("cosine", f["cosine"].astype(float), x.guess))
        for rule, score, guess in rows:
            tick = time.perf_counter()
            q = evaluate(book, truth, score, guess)
            panel.append(dict(model=model, rule=rule, **q))
            print(
                tag,
                model,
                rule,
                *[round(q[k], 5) for k in ("map", "p80", "acc", "c", "e")],
                flush=True,
            )
            for k, name in enumerate(book.keys):
                a = truth.tag[:, k]
                b = guess[:, k]
                cells = np.bincount(a.astype(int) * 3 + b, minlength=9)
                by_topic.append(
                    dict(
                        model=model,
                        rule=rule,
                        topic=name,
                        documents=len(a),
                        correct=int((a == b).sum()),
                        **{
                            f"true{i}_pred{j}": cells[i * 3 + j] for i in range(3) for j in range(3)
                        },
                    )
                )
            stats = estimate(book, truth, score, guess, idx)
            reports[f"{model}_{rule}"] = stats
            for key, vals in stats.items():
                lo, hi = np.nanquantile(vals[1:], [0.025, 0.975])
                if abs(q[key] - vals[0]) > 1e-10:
                    raise ArithmeticError("Metric disagreement")
                intervals.append(
                    dict(
                        model=model,
                        rule=rule,
                        metric=key,
                        value=vals[0],
                        lo=lo,
                        hi=hi,
                        samples=int(np.isfinite(vals[1:]).sum()),
                    )
                )
            print("recorded", round(time.perf_counter() - tick, 2), flush=True)
    for name, z in reports.items():
        for other, ref in reports.items():
            if other == name:
                continue
            for k, v in z.items():
                u = v - ref[k]
                lo, hi = np.nanquantile(u[1:], [0.025, 0.975])
                paired.append(
                    dict(
                        model=name,
                        base=other,
                        metric=k,
                        difference=u[0],
                        lo=lo,
                        hi=hi,
                        samples=int(np.isfinite(u[1:]).sum()),
                    )
                )
    prefix = f"clause_scores_{stage}"
    write(prefix, panel)
    write(prefix + "_intervals", intervals)
    write(prefix + "_diff", paired)
    write(prefix + "_topics", by_topic)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("lock", "check"):
        lock(cmd)
    else:
        grades(cmd, ("lexical", "external") if cmd == "pilot" else READERS)
