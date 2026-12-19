"""Score independent answers after verifying input bindings. Never publish response text."""

import gc
import sys
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.data import RESULTS, key
from src.finish_contract import ALL, PRIMARY

from .common import score, write
from .finish_generate import check, queue
from .turn_inputs import answers
from .turn_meaning import AXES, cosine, implication
from .turn_score import unknown
from .volume_data import full


def select(stage, family):
    cases = pd.read_csv(RESULTS / f"finish_{stage}_inputs.csv")
    roles = PRIMARY if family == "base" else ALL
    if family not in ("base", "all"):
        raise ValueError("Choose base or all")
    if len(cases) != len(ALL) * (1366 if stage == "test" else 8):
        raise ValueError("Unexpected panel size")
    return cases[cases.role.isin(roles)].reset_index(drop=True)


def observed(stage, family, practice=False):
    meta = select(stage, family)
    calls, meter = [], []
    if practice:
        if stage != "pilot":
            raise ValueError("Only practice on the small panel")
        trial = meta.copy()
        trial["seconds"] = trial.tokens * 0.003
        trial["first"] = trial.seconds * 0.90
        trial["prepare"] = 0.001
        trial["generated"] = 4
        trial["text"] = "Example"
        trial["peak"] = 0
        return trial, []
    for task in queue(stage, family):
        data = check(task)
        meter.append(
            dict(
                task=task,
                setup=data["setup"],
                n=len(data["records"]),
                elapsed=sum(row["seconds"] for row in data["records"]),
                responses=sum(len(row["results"]) for row in data["records"]),
            )
        )
        for serial, question in enumerate(data["records"]):
            for obs in question["results"]:
                fields = {
                    k: obs[k]
                    for k in (
                        "tokens",
                        "slot",
                        "text",
                        "generated",
                        "seconds",
                        "first",
                        "prepare",
                        "peak",
                    )
                }
                calls.append(
                    dict(
                        item=question["item"],
                        task=task,
                        serial=serial,
                        issued=obs["role"],
                        **fields,
                    )
                )
    by = ["task", "serial", "slot", "item", "issued", "tokens"]
    records = pd.DataFrame(calls)
    if len(records) != meta["new"].sum() or len(records) != len(records.drop_duplicates(by)):
        raise ValueError("Missing or repeated answer")
    result = meta.merge(records, on=by, how="outer", validate="many_to_one", indicator=True)
    if not (result._merge == "both").all() or len(result) != len(meta):
        raise ValueError("A booked call does not match the answer file")
    return result.drop(columns="_merge"), meter


def comparison(issued):
    rows = []
    for (a, b), g in issued[issued.role.isin(PRIMARY)].groupby(["item", "fingerprint"]):
        if len(g) < 2:
            continue
        if g.book.nunique() != 1 or g.tokens.nunique() != 1:
            raise ValueError("Same prompt at different prices")
        rows.append(
            dict(
                book=g.book.iloc[0],
                item=a,
                fingerprint=b,
                n=len(g),
                distinct=g.answer.nunique(),
                change=g.f1.max() - g.f1.min(),
                generation=g.generated.max() - g.generated.min(),
                timing=g.seconds.max() - g.seconds.min(),
            )
        )
    if not rows:
        return [dict(groups=0, calls=0, different=0, score=0, maximum=0, timing=0)]
    x = pd.DataFrame(rows)
    return [
        dict(
            groups=len(x),
            calls=x.n.sum(),
            different=(x.distinct > 1).sum(),
            score=(x.change > 0).sum(),
            maximum=x.change.max(),
            timing=x.timing.mean(),
        )
    ]


def evaluate(stage, family, practice=False):
    if stage not in ("test", "pilot") or (stage != "pilot" and practice):
        raise ValueError("Invalid panel or fixture")
    data, logs = observed(stage, family, practice)
    prefix = f"finish_{stage}_{family}"
    marks = pd.read_csv(RESULTS / f"finish_{stage}_screens_items.csv")
    by = ["book", "index", "item", "role", "display", "words", "cap"]
    t = data.merge(marks, on=by, how="left", validate="one_to_one", indicator=True)
    if not (t._merge == "both").all() or t["words"].gt(t["cap"]).any():
        raise ValueError("Missing source grade or invalid length")
    refs = answers()
    questions = {j: full(j)["questions"] for j in sorted(t.book.unique())}
    pairs = []
    measured = []
    for row in t.itertuples(index=False):
        ref = refs[questions[row.book][row.index]].strip()
        ans = row.text.strip()
        unused = unknown(ans)
        em, f1 = (0, 0.0) if unused else score(ans, [ref])
        measured.append(
            dict(
                answer=key(ans),
                ref=key(ref),
                length=len(ans.split()),
                em=em,
                f1=f1,
                abstain=int(unused),
                limited=int(row.generated >= 80),
                joint=f1 * row.complete,
                joint_em=em * row.complete,
                first_f1=f1 * row.any_all,
            )
        )
        pairs.append((ref, ans))
    m = pd.concat([t.drop(columns=["text", "_merge"]), pd.DataFrame(measured)], axis=1)
    if practice:
        for k in ("cosine", *AXES):
            m[k] = 0.0
        return m
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = clock()
    sims, sx = cosine(pairs)
    mid = clock()
    gc.collect()
    nli, nx = implication(pairs)
    end = clock()
    m["cosine"] = np.where(m.abstain, 0.0, sims)
    for k, name in enumerate(AXES):
        m[name] = np.where(m.abstain, 0.0, nli[:, k])
    count = m["new"] == 1
    write(
        prefix + "_work",
        [
            dict(
                answers=len(m),
                actual=count.sum(),
                generator_s=m.loc[count, "seconds"].sum(),
                prefill=m.loc[count, "tokens"].sum(),
                decoded=m.loc[count, "generated"].sum(),
                cosine_s=mid - start,
                nli_s=end - mid,
                **sx,
                **nx,
            )
        ],
    )
    write(prefix + "_times", logs)
    write(prefix + "_identical", comparison(m))
    m = m.sort_values(["book", "item", "role"]).reset_index(drop=True)
    m.to_csv(RESULTS / (prefix + "_answers.csv"), index=False)
    print(
        m.groupby("role")[
            ["f1", "em", "joint", "abstain", "complete", "cosine", "agree", "tokens", "seconds"]
        ]
        .mean()
        .round(4)
        .to_string(),
        flush=True,
    )
    return m


if __name__ == "__main__":
    if sys.argv[1:] == ["practice"]:
        d = evaluate("pilot", "all", True)
        print("Fixture only", len(d))
    else:
        evaluate(*sys.argv[1:])
