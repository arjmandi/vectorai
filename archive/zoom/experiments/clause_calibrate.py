"""Lock calibration using development predictions and replay on untouched scores."""

import json
import sys
import time

import numpy as np

from experiments.clause_inference import write
from src.clause_data import CACHE, ROOT, read
from src.clause_metric import classify, evaluate
from src.obligation import Inputs, grades, losses, odds, rate, train_maps, transform, transitions

MODELS = ("shared", "early", "rank", "reverse", "average", "external", "lexical")
DEST = ROOT / "output" / "clauses"


def inputs(book, model):
    name = book.name
    if model == "external":
        with np.load(CACHE / f"external-{name}.npz") as f:
            return Inputs.external(book, odds(f["score"]), np.log(np.clip(f["probs"], 1e-14, 1)))
    if model == "lexical":
        with np.load(CACHE / f"lexical-{name}.npz") as f:
            return Inputs.external(book, f["score"].astype(float), f["tag"].astype(float))
    if model not in MODELS:
        if model.startswith("mix_"):
            return Inputs.shared(book, np.load(CACHE / f"{model}-{name}.npy"))
        raise ValueError(model)
    if model == "rank":
        x = np.load(CACHE / f"shared-{name}-map-normal.npy")
    else:
        x = np.load(CACHE / f"shared-{name}-mean-normal.npy")
        if model == "early":
            x[1] = x[0]
        if model in ("reverse", "average"):
            y = np.load(CACHE / f"shared-{name}-mean-reverse.npy")
            x = y if model == "reverse" else 0.5 * (x + y)
    return Inputs.shared(book, x)


def choose(book, x, a):
    maps, saved = train_maps(book, x, a)
    evidence = {
        k: evaluate(book, a, u, x.guess)
        for k, u in [("raw", x.score), ("scale", maps["scale"]), ("joint", maps["joint"])]
    }
    best = min(evidence, key=lambda k: (-(evidence[k]["map"] + evidence[k]["p80"]), k))
    classification = {}
    for k, j in grades(x, maps):
        m = classify(a.tag, j)
        classification[k] = float(np.mean([m["acc"], m["c"], m["e"]]))
    judge = min(classification, key=lambda k: (-classification[k], k))
    # A monotone one-dimensional rescaling transports the raw ordering to probabilities.
    use = "scale" if best == "raw" else best
    costs = losses(a.marked, rate(maps[use]), x.edge, book.ptr)
    candidates = [
        k for k in costs if k != "off" and not (k.startswith("net_") and not np.any(x.edge > 0))
    ]
    beta = min(candidates, key=lambda k: (costs[k], k))
    specs = dict(
        evidence=best,
        decision=judge,
        calibration=use,
        association=beta,
        coefficients=saved,
        held_loss=costs,
        held_decisions=classification,
        held_evidence={k: [a["map"], a["p80"]] for k, a in evidence.items()},
    )
    return maps, specs


def project(book, x, maps, specs):
    chosen = dict(grades(x, maps))[specs["decision"]]
    use = specs["calibration"]
    posterior = rate(maps[use])
    p, q = transitions(posterior, x.edge, book.ptr, specs["association"])
    score = x.score if specs["evidence"] == "raw" else maps[use]
    return dict(
        prob=posterior,
        p=p,
        q=q,
        guess=chosen,
        score=score,
        edge=x.edge,
        raw=x.score,
        polarity=x.polarity,
        mentioned=rate(maps["present"]),
        positive=rate(maps["positive"]),
    )


def outfile(model, stage):
    return CACHE / f"calibrated-{model}-{stage}.npz"


def run(stage, model, emit=True):
    if stage not in ("dev", "test"):
        raise ValueError(stage)
    book = read(stage)
    estimate = inputs(book, model)
    path = DEST / (model + ".json")
    t = time.perf_counter()
    if stage == "dev":
        a = book.marks()
        maps, specs = choose(book, estimate, a)
        if emit:
            DEST.mkdir(exist_ok=True, parents=True)
            path.write_text(json.dumps(specs, indent=2, sort_keys=True, allow_nan=False) + "\n")
    else:
        specs = json.loads(path.read_bytes())
        maps = transform(book, estimate, specs["coefficients"])
    batch = project(book, estimate, maps, specs)
    if emit:
        np.savez(outfile(model, stage), **batch)
    print(
        model,
        stage,
        specs["evidence"],
        specs["decision"],
        specs["association"],
        round(time.perf_counter() - t, 3),
        flush=True,
    )
    if stage == "test":
        return
    rows = [
        dict(model=model, rule="raw", **evaluate(book, a, estimate.score, estimate.guess)),
        dict(model=model, rule="selected", **evaluate(book, a, batch["score"], batch["guess"])),
    ]
    if model == "lexical":
        with np.load(CACHE / f"lexical-{stage}.npz") as f:
            rows.append(
                dict(model=model, rule="cosine", **evaluate(book, a, f["cosine"], estimate.guess))
            )
    for r in rows:
        print(
            model,
            r["rule"],
            *[round(r[k], 4) for k in ("map", "p80", "p80all", "acc", "c", "e")],
            flush=True,
        )
    if emit:
        write(f"clause_dev_{model}", rows)


if __name__ == "__main__":
    for model in sys.argv[2:] or MODELS:
        run(sys.argv[1], model)
