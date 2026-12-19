"""Grade a sealed wave using responses and reference answers only after generation."""

import gc
import hashlib
import sys
import time

import numpy as np
import orjson
import pandas as pd

from src.data import RESULTS, key
from src.turn_brief import ceilings
from src.turns import COSTS, formatted

from .brief_data import TAGS, iterate, tag
from .common import score, tokens, write
from .hop_data import chapter
from .turn_inputs import ROOT, answers
from .turn_meaning import AXES, cosine, implication
from .turn_score import unknown

PROGRESS = ("brief", "original")
BILL = ("seconds", "prefill", "generated", "prepare", "first")


def inventory(task):
    meta = pd.read_csv(RESULTS / "brief_inputs.csv")
    work = meta[meta.wave.map(tag) == task].copy()
    inputs = (ROOT / f"{task}-inputs.json").read_bytes()
    sealed = orjson.loads(inputs)
    assert len(work) == 10 * len(sealed) and len(sealed) == (4 if task == "bookpilot" else 76)
    fp = {(row.item, row.role, row.level): row.fingerprint for row in work.itertuples(index=False)}
    for case in sealed:
        for alt in case["turns"]:
            for level, text in enumerate(alt["users"]):
                assert key(formatted(text)) == fp[case["item"], alt["role"], level]
    return sealed, hashlib.sha256(inputs).hexdigest(), work


def checked(task, practice):
    cases, digest, meta = inventory(task)
    if practice:
        tmp = meta.copy()
        tmp["generated"] = 2
        tmp["seconds"] = tmp["tokens"] * 0.003
        tmp["prepare"] = 0.0001
        tmp["first"] = 0.5 * tmp["seconds"]
        tmp["text"] = "Example."
        return tmp, 0.0
    output = orjson.loads((ROOT / f"{task}-outputs.json").read_bytes())
    if output["digest"] != digest:
        raise ValueError("Reader used different prompts")
    rows = []
    for req, obs in zip(cases, output["records"], strict=True):
        assert obs["item"] == req["item"] and len(obs["results"]) == 10
        assert obs["seconds"] >= sum(v["seconds"] for v in obs["results"]) - 1e-5
        for line in obs["results"]:
            if line["kept"]:
                assert line["offset"] - line["dropped"] == line["kept"]
            assert req["turns"][line["slot"]]["role"] == line["role"]
            assert (
                0 < line["generated"] <= 80
                and 0 <= line["prepare"] <= line["first"] <= line["seconds"]
            )
            rows.append(dict(item=obs["item"], **line))
    out = pd.DataFrame(rows)
    columns = ["item", "role", "level", "tokens", "kept", "prefill"]
    m = meta.merge(out, on=columns, how="outer", validate="one_to_one", indicator=True)
    assert (m._merge == "both").all()
    return m.drop(columns="_merge"), output["setup"]


def context(prefix):
    base = "race_live_" + prefix
    prices = pd.read_csv(RESULTS / (base + "_books.csv"))
    method = pd.read_csv(RESULTS / (base + "_plan.csv")).set_index("role").loc["cap4", "method"]
    return prices[
        (prices["mode"] == "nested") & (prices.subset == "primary") & (prices.method == method)
    ].set_index("book")


def sources(task):
    scores = {}
    refs = answers()
    questions = {}
    for info, lines, _ in iterate():
        if tag(info["wave"]) != task:
            continue
        j = info["book"]
        if j not in questions:
            questions[j] = chapter(j)["questions"]
        q = questions[j][info["index"]]
        assert key(q) == info["question"]
        ref = refs[q].strip()
        for details, msg, body in lines:
            r = tokens(ref)
            measure = (
                ceilings([tokens(s) for s in body], r)
                if r
                else dict(words=0, exact=np.nan, span=np.nan, bag=np.nan, coverage=np.nan)
            )
            data = dict(
                ref_words=len(ref.split()),
                ref_tokens=measure["words"],
                span_exact=measure["exact"],
                best_span=measure["span"],
                best_bag=measure["bag"],
                coverage=measure["coverage"],
            )
            scores[info["item"], details["role"], details["level"]] = (
                key(formatted(msg)),
                ref,
                data,
            )
    return scores


def name(role, level):
    return role + str(COSTS[level]) if role in PROGRESS else role


def grade(task, practice=False):
    if not practice:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    m, setup = checked(task, practice)
    base = context("pilot" if task == "bookpilot" else "test")
    truth = sources(task)
    pairs = []
    scores = []
    assert len(truth) == len(m)
    for row in m.itertuples(index=False):
        fp, ref, upper = truth[row.item, row.role, row.level]
        assert fp == row.fingerprint
        answer = row.text.strip()
        unused = unknown(answer)
        em, f1 = (0, 0.0) if unused else score(answer, [ref])
        cost = base.loc[row.book]
        actual = row.role in PROGRESS
        entry = dict(
            method=name(row.role, row.level),
            answer=key(answer),
            f1=f1,
            em=em,
            joint=f1 * row.complete,
            abstain=int(unused),
            length=len(answer.split()),
            limited=int(row.generated >= 80),
            read=cost.warm / cost.n if actual else 0.0,
            initial=cost.total / cost.n if actual else 0.0,
            **upper,
        )
        scores.append(entry)
        pairs.append((ref, answer))
    tables = pd.concat(
        [m.drop(columns="text").reset_index(drop=True), pd.DataFrame(scores)], axis=1
    )
    if practice:
        tables["cosine"] = 0.0
        for k in AXES:
            tables[k] = 0.0
    else:
        now = time.perf_counter()
        sims, similar = cosine(pairs)
        split = time.perf_counter()
        tables["cosine"] = np.where(tables.abstain, 0.0, sims)
        gc.collect()
        nli, counts = implication(pairs)
        end = time.perf_counter()
        for i, k in enumerate(AXES):
            tables[k] = np.where(tables.abstain, 0.0, nli[:, i])
        write(
            "brief_" + task + "_work",
            [
                dict(
                    rows=len(tables),
                    setup_s=setup,
                    generation_s=m.seconds.sum(),
                    cosine_s=split - now,
                    nli_s=end - split,
                    **similar,
                    **counts,
                )
            ],
        )
    issued = tables.sort_values(["item", "role", "level"]).copy()
    for col in BILL:
        issued["total_" + col] = issued.groupby(["item", "role"])[col].cumsum()
    issued["warm"] = issued.read + issued.total_seconds
    issued["cold"] = issued.initial + issued.total_seconds
    assert len(issued.groupby(["item", "method"])) == len(issued)
    if not practice:
        issued.to_csv(RESULTS / ("brief_" + task + "_items.csv"), index=False)
    return issued


if __name__ == "__main__":
    if sys.argv[1] not in TAGS:
        raise ValueError("Unknown group")
    frame = grade(sys.argv[1])
    print(
        sys.argv[1], len(frame), frame.ref_tokens.min(), round(frame.seconds.sum(), 1), flush=True
    )
