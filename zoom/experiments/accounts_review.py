"""Assemble input for one independent comparison without publishing generated or source texts."""

import argparse
import hashlib
import json

import numpy as np

from src.data import CACHE, OUT

from .accounts_data import CAPS, HOME, books, refs
from .accounts_eval import CHANGES, MEASURES, WIDTHS, summarize
from .accounts_metrics import calc
from .common import write


def prepare(split, limit=96, alternatives=False):
    docs = books(split)
    paths = json.loads((HOME / f"paths-{split}.json").read_bytes())
    labels = refs(split)
    arms = [
        "lead",
        "front",
        "single",
        "anchor",
        "hierarchy",
        "joint",
        "once",
        "same_free",
        "rank",
        "rank_free",
        "rank_greedy",
        "free_levels",
    ]
    examples = [i for i in range(len(docs)) if any(labels[i])]
    outputs = [[[docs[i].show(z) for z in paths[i][k]] for k in arms] for i in examples]
    if alternatives:
        extra = json.loads((HOME / f"new-views-{split}.json").read_bytes())
        names = list(extra[0])
        arms += names
        for row, i in enumerate(examples):
            outputs[row].extend([extra[i][k] for k in names])
    key = "accounts_extend" if alternatives else "accounts"
    (HOME / (key + "_texts.json")).write_text(
        json.dumps(dict(output=outputs, target=[labels[i] for i in examples], arms=arms))
    )
    if alternatives:
        return
    group = [i for i in range(len(docs)) if all(labels[i])]
    ids = sorted(group, key=lambda i: hashlib.sha256(docs[i].body.encode()).digest())[:limit]
    requests = [
        "\nGive one headline of about 20 words, at most 48. Identify who, the issue, and the outcome or current status where available. Print just the headline.",
        "\nSummarize in about 100 words, at most 144. Identify parties, the claim, key events, remedy, and outcome or current status where available. Print just the summary.",
    ]
    rows = [
        dict(
            prefix="Use only the account between the delimiters. Preserve qualifications, distinguish allegations from outcomes and do not infer missing details.\n<account>\n"
            + docs[i].body
            + "\n</account>",
            requests=requests,
            limits=[96, 260],
        )
        for i in ids
    ]
    (HOME / "cohort.json").write_text(json.dumps(ids))
    (CACHE / "gen_accounts_inputs.json").write_text(json.dumps(rows, ensure_ascii=False))


def compare(split):
    ids = json.loads((HOME / "cohort.json").read_bytes())
    results = json.loads((CACHE / "gen_accounts_outputs.json").read_bytes())
    assert len(ids) == len(results)
    targets = refs(split)
    values = {k: [] for k in ["qwen", "clipped"]}
    record = []
    for i, rec in enumerate(results):
        row = []
        trimmed = []
        for j, reply in enumerate(rec["answers"]):
            s = reply["text"]
            words = s.split()
            want = targets[ids[i]][j]
            y = " ".join(words[: CAPS[j]])
            for output, score in [(s, row), (y, trimmed)]:
                score.append(
                    [
                        *calc(output, want),
                        len(output.split()),
                        0.0,
                        0.0,
                        not bool(output),
                        0.0,
                        0.0,
                        0.0,
                    ]
                )
            record.append(
                [
                    j,
                    len(words) > CAPS[j],
                    reply["seconds"],
                    reply["input"],
                    reply["generated"],
                    reply["peak_gb"],
                ]
            )
        values["qwen"].append(row)
        values["clipped"].append(trimmed)
    assert len(values["qwen"][0][0]) == len(MEASURES + WIDTHS + CHANGES)
    a = np.array(record)
    info = []
    for j in [0, 1]:
        t = a[a[:, 0] == j]
        info.append(
            dict(
                level=j,
                n=len(t),
                over_cap=t[:, 1].mean(),
                seconds=t[:, 2].sum(),
                input=t[:, 3].sum(),
                output=t[:, 4].sum(),
                peak=t[:, 5].max(),
            )
        )
    write("accounts_generation_cost", info)
    values = {k: np.array(v) for k, v in values.items()}
    with np.load(HOME / f"accounts_{split}.npz") as f:
        for k in ["front", "single", "hierarchy", "joint", "rank", "rank_free", "free_levels"]:
            values[k] = f[k][ids]
    if (HOME / f"accounts_extra_{split}.npz").exists():
        with np.load(HOME / f"accounts_extra_{split}.npz") as f:
            for k in f.files:
                values[k] = f[k][ids]
    summarize(values, "accounts_generation", ["qwen", "clipped"], list(values))
    import pandas as pd

    for suffix in ["", "_diff"]:
        file = OUT.parent / "results" / ("accounts_generation" + suffix + ".csv")
        frame = pd.read_csv(file)
        if suffix:
            frame = frame.loc[~frame.metric.isin(["lost", "union"])]
        else:
            frame.loc[
                frame.method.isin(["qwen", "clipped"]), ["runs", "units", "lost", "erased", "union"]
            ] = np.nan
        frame.to_csv(file, index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=["prepare", "compare", "extend"])
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=96)
    a = p.parse_args()
    if a.job == "compare":
        compare(a.split)
    else:
        prepare(a.split, a.n, a.job == "extend")
