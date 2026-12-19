"""Choose conditional computation at fixed checkpoints. Hold its calibration out of selection."""

import json
import sys
import time

import numpy as np

from experiments.clause_calibrate import DEST
from experiments.clause_inference import write
from src.clause_data import CACHE, Library, read
from src.clause_exit import NAMES, QUALITY, buy, choose, describe, fill, fraction, static
from src.clause_metric import evaluate, initial
from src.frontier import upper


def trials(book, truth, groups, out):
    for policy in NAMES:
        opened = buy(groups, out[0], policy)
        pred = fill(opened, *out)[1]
        scores = evaluate(book, truth, *initial(book, pred))
        yield dict(
            policy=policy,
            eighths=fraction(policy),
            fixed=static(policy),
            **describe(groups, opened),
            **scores,
        )


def match(rows, choices):
    fixed = [s for s in rows if s["fixed"]]
    report = []
    for criterion, key in choices.items():
        main = next(s for s in rows if s["policy"] == key)
        for q in (*QUALITY, "mean", "p80all"):
            frontier = upper(
                [[v["layer_tokens"] for v in fixed]],
                [[v[q] for v in fixed]],
                [[main["layer_tokens"]]],
            )
            opt = frontier.value.item()
            report.append(
                dict(
                    criterion=criterion,
                    method=key,
                    metric=q,
                    cost=main["layer_tokens"],
                    score=main[q],
                    reference=opt,
                    delta=main[q] - opt,
                    left=fixed[frontier.left.item()]["policy"],
                    right=fixed[frontier.right.item()]["policy"],
                    weight_right=frontier.weight.item(),
                )
            )
    return report


def run(stage):
    if stage not in ("dev", "test"):
        raise ValueError(stage)
    plan = DEST / "exits.json"
    if stage == "test" and not (DEST / "grade.json").exists():
        raise ValueError("Lock the choice of evidence rules first")
    book = read(stage)
    lib = Library(book)
    groups = [d[0] for d in lib.options]
    out = np.load(CACHE / f"shared-{stage}-mean-normal.npy")
    t = time.perf_counter()
    if stage == "test":
        choices = json.loads(plan.read_bytes())
    truth = book.marks(release=stage == "test")
    rows = list(trials(book, truth, groups, out))
    if stage == "dev":
        choices = choose(rows)
        plan.write_text(json.dumps(choices, indent=2, sort_keys=True) + "\n")
    for criterion, key in choices.items():
        use = buy(groups, out[0], key)
        x = fill(use, *out)
        np.save(CACHE / f"mix_{criterion}-{stage}.npy", x, allow_pickle=False)
    for row in rows:
        if row["policy"] in {"full", "early", *choices.values()}:
            print(
                row["policy"], *[round(row[k], 5) for k in ("work", *QUALITY, "mean")], flush=True
            )
    write(f"clause_exit_{stage}", rows)
    write(f"clause_exit_{stage}_matched", match(rows, choices))
    print(stage, choices, round(time.perf_counter() - t, 3), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
