"""Compute and score jointly optimized views without using labels during search."""

import json
import sys
import time

import numpy as np

from experiments.clause_calibrate import DEST, outfile
from experiments.clause_inference import write
from experiments.clause_views import comparison, details, display, stats, tables
from src.claim_mask import Requirements
from src.clause_data import read
from src.coupled_views import Planner
from src.show_evidence import CAPS

BUDGETS = (0, 1, 4, 16, 64, 128)


def nested(book, data, axis, dependence, epsilon=0.001):
    caps = CAPS[axis]
    cost = book.words if axis == "word" else np.ones(len(book.words), int)
    left, right = ("p", "q") if dependence else ("prob", "prob")
    opened = np.empty((len(BUDGETS), len(caps), len(cost), len(book.keys)), bool)
    track = np.empty((len(BUDGETS), len(book), len(book.keys), 6))
    start = time.perf_counter()
    for i, r in enumerate(book.rows):
        for j in range(len(book.keys)):
            law = Requirements(data[left][r, j], data[right][r, j], cost[r])
            x = list(Planner(law, caps).trace(BUDGETS[-1], epsilon, BUDGETS[:-1]))
            assert x[-1].regret <= epsilon + 1.0e-14 or x[-1].popped == BUDGETS[-1]
            for k, fee in enumerate(BUDGETS):
                z = next((v for v in x if v.popped >= fee), x[-1])
                assert z.popped <= fee
                opened[k, :, r, j] = z.views
                track[k, i, j] = [z.low, z.high, z.popped, z.calls, z.reused, z.remaining]
    return opened, track, time.perf_counter() - start


def run(stage, model, axis="word"):
    if stage not in ("dev", "test"):
        raise ValueError("use dev or test")
    book = read(stage)
    selected = json.loads((DEST / (model + "-views.json")).read_bytes())[axis]["direct"]
    if stage == "test" and not (DEST / "grade.json").exists():
        raise ValueError("Freeze selections before the test")
    with np.load(outfile(model, stage)) as f:
        data = dict(f)
    views = {
        name: nested(book, data, axis, law)
        for law, name in [(True, "coupled"), (False, "separable")]
    }
    truth = book.marks(release=stage == "test")
    info = stats(book, truth)
    observed = {}
    out = []
    traces = []
    for name, (masks, track, paid) in views.items():
        for k, steps in enumerate(BUDGETS):
            active = info["pos"]
            x = masks[k]
            if (x[:-1] & ~x[1:]).any():
                raise ArithmeticError("Broken path")
            d = details(book, truth, data, info, x, axis, model not in ("lexical", "external"))
            score, upper, purchases, calls, reused, queue = np.moveaxis(track[k], -1, 0)
            for group, pick in [
                ("all", np.ones_like(active)),
                ("mentioned", active),
                ("none", ~active),
            ]:
                gap = (upper - score)[pick]
                traces.append(
                    dict(
                        model=model,
                        name=name,
                        axis=axis,
                        stage=stage,
                        cap=steps,
                        group=group,
                        n=int(pick.sum()),
                        trace_s=paid,
                        popped=purchases[pick].mean(),
                        calls=calls[pick].mean(),
                        reused=reused[pick].mean(),
                        queue=queue[pick].mean(),
                        lower=score[pick].mean(),
                        upper=upper[pick].mean(),
                        unresolved=int((gap > 0.001 + 1e-14).sum()),
                        closed=int((gap < 1e-12).sum()),
                        max_gap=gap.max(),
                        gap=gap.mean(),
                        joint=d["joint"][:, pick].mean(),
                        complete=d["complete"][:, pick].mean(),
                        words=d["words"][:, pick].mean(),
                    )
                )
            if steps == 0:
                observed[name + "_start"] = d
            if steps == BUDGETS[-1]:
                observed[name] = d
                out.extend(tables(model, name, axis, info, d, paid))
                print(
                    name,
                    model,
                    stage,
                    axis,
                    float(d["joint"][:, active].mean()),
                    traces[-3],
                    flush=True,
                )
    for name in dict.fromkeys(
        ["chain", "chain_reverse", "independent_reverse", "chain_single", selected]
    ):
        observed[name], rows = display(book, data, truth, model, name, axis, info)
        out.extend(rows)
    stem = f"clause_joint_{model}_{stage}_{axis}"
    write(stem, out)
    write(stem + "_trace", traces)
    if stage == "test":
        idx = np.random.default_rng(83).multinomial(
            len(book), np.full(len(book), 1 / len(book)), size=5000
        )
        diffs = comparison(
            model,
            "coupled",
            axis,
            info,
            observed["coupled"],
            {k: v for k, v in observed.items() if k != "coupled"},
            idx,
        )
        for t in diffs:
            t["primary"] = int(
                t["level"] == "mean"
                and t["metric"] == "joint"
                and t["group"] == "mentioned"
                and t["base"] in ("separable", "chain_reverse", selected)
                and axis == "word"
                and model == "shared"
            )
            if t["primary"]:
                flag = info["pos"]
                raw = (
                    observed["coupled"]["joint"].astype(float) - observed[t["base"]]["joint"]
                ) * flag[None]
                draw = (idx @ raw.mean(0).sum(-1)) / (idx @ flag.sum(-1))
                t["adjusted_lo"], t["adjusted_hi"] = np.quantile(draw, [0.025 / 3, 1 - 0.025 / 3])
            else:
                t["adjusted_lo"] = t["adjusted_hi"] = np.nan
        write(stem + "_diff", diffs)


if __name__ == "__main__":
    for key in sys.argv[2:]:
        run(sys.argv[1], key)
        if key == "shared":
            run(sys.argv[1], key, "span")
