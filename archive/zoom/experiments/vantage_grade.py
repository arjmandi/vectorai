"""Grade commitments from the new domain only after every delivery has been sealed."""

import sys
from collections import Counter

import numpy as np

from src.council import committee_cost
from src.folio_data import data
from src.vantage_data import SIZES, articles, require, table, write
from src.vantage_log import check, read
from src.vantage_vote import AT, EARLY, FIXED, LIMIT, QUEUED, Election
from src.velocity_apply import FOUR, QWEN, VOCAB, charges
from src.velocity_fit import DEPTHS
from src.velocity_store import check_seals

from .council_fit import readout
from .velocity_select import load_models


def marks():
    result = {}
    for x in data("dev"):
        if x["source"] == "Gutenberg":
            continue
        for q in x["questions"]:
            i = q["question_unique_id"]
            z, d = q["gold_label"], q["difficult"]
            require(i not in result and z in (1, 2, 3, 4) and d in (0, 1))
            result[i] = (z - 1, d)
    require(len(result) == SIZES["dev"][1])
    return result


def head(name, stage, voter):
    if name == "native":
        return VOCAB
    if name in ("tile", "raw28"):
        return FOUR
    if name == "change28":
        return int(charges(voter.gates["change"], False)[AT])
    if name == "vote28":
        return int(committee_cost(voter.gates, "local")[1][AT])
    require(name in EARLY)
    j = DEPTHS.index(stage) if stage < 36 else len(DEPTHS) - 1
    start = voter.rule(name)["start"]
    require(j >= start)
    family = name.split("_")[0]
    if family == "raw":
        bill = FOUR * (j - start + 1)
    else:
        prefix, _, running = committee_cost(voter.gates, family)
        bill = int(prefix[j])
        if start:
            require(not running)
            bill -= int(prefix[start - 1]) - FOUR * DEPTHS[start - 1]
    return bill + VOCAB * int(stage == 36)


def cost(lengths, stages, p, calls, name, voter):
    work = sum(
        head(name, int(d), voter)
        + int(d) * (QWEN.dense * width + QWEN.pair * (p * width + width * (width + 1) // 2))
        for width, d in zip(lengths, stages, strict=True)
    )
    extra = 0
    for r in calls:
        a, b = r["start"], r["end"]
        t = r["tokens"]
        require(sum(lengths[a:b]) == t and len(set(r["stage"])) == 1)
        extra += (
            r["stage"][0]
            * QWEN.pair
            * (t * t - sum(width * (width + 1) // 2 for width in lengths[a:b]))
        )
    return work, extra


def grade(voter, article, domain, human, hard, x, streams):
    base = streams["serial", "native"][0]
    ref = human == base
    lengths = list(map(len, article.tails()))
    p = x["prefix"]
    by_depth = {w["layers"]: w for w in x["build"]}
    for (mode, k), (z, d) in streams.items():
        right = z == human
        diff = z != base
        cutoff = LIMIT if k in FIXED else 36
        w = by_depth[cutoff]
        require(int(np.max(d)) <= cutoff and k in streams_names(streams, mode))
        calls = [r for r in x["calls"] if r["queued"] == (mode == "queue") and r["reader"] == k]
        require(sum(r["tokens"] for r in calls) == sum(lengths))
        arith, extra = cost(lengths, d, p, calls, k, voter)
        times = sum(r["seconds"] for r in calls)
        writer = w["seconds"] + (x["native"] if k == "native" else 0)
        changes = Counter(map(int, d))
        # Two separate questions. What changes versus the serial native model?
        # What changes solely from queuing the same computation?
        own = streams["serial", k][0]
        shift = own != z
        yield dict(
            article=article.number,
            source=domain,
            mode=mode,
            method=k,
            n=len(human),
            difficult=int(hard.sum()),
            correct=int(right.sum()),
            hard=int(right[hard].sum()),
            fixed=int((right & ~ref).sum()),
            lost=int((ref & ~right).sum()),
            same=int((~diff).sum()),
            same_hard=int((~diff & hard).sum()),
            moved=int(shift.sum()),
            helped=int((shift & right).sum()),
            hurt=int((shift & (own == human)).sum()),
            length=p,
            tokens=sum(lengths),
            depth=cutoff,
            storage=w["bytes"],
            layers=int(d.sum()),
            at36=changes[36],
            **{"at" + str(j): changes[j] for j in DEPTHS},
            calls=len(calls),
            arithmetic=arith,
            padding_bound=extra,
            write_work=(cutoff - 1) * (p * QWEN.dense + QWEN.pair * p * (p + 1) // 2)
            + p * QWEN.write,
            writer=writer,
            reader=times,
            total=writer + times,
        )


def streams_names(streams, mode):
    return [k for stream, k in streams if stream == mode]


def run(verify):
    check_seals(
        "VANTAGE-PLAN",
        "VANTAGE-INPUTS",
        "VANTAGE-READER",
        "VANTAGE-PILOT",
        "VANTAGE-DELIVERIES",
        "VANTAGE-GRADER",
    )
    choice, params = readout()
    gates, _ = load_models()
    voter = Election(gates, params, choice["rules"])
    sources = [r["source"] for r in table("inputs") if r["split"] == "dev"]
    truth = marks()
    rows = []
    general = []
    for art, stamp in zip(articles("dev"), table("deliveries"), strict=True):
        x, t, r = read(art)
        streams, c = check(art, voter, x, t)
        require(stamp == {k: str(v) for k, v in {**r, **c}.items()})
        gold, hard = np.array([truth.pop(k) for k in art.keys()], int).T
        require(set(streams_names(streams, "queue")) == set(QUEUED))
        rows.extend(grade(voter, art, sources[art.number], gold, hard.astype(bool), x, streams))
        general.append(
            dict(
                article=art.number,
                launch=x["launch"],
                readouts=x["readouts"],
                trace=x["trace"],
                sibling=x["sibling"],
                peak=x["peak"],
                verify=x["verify"],
                seconds=sum(w["seconds"] for w in x["build"])
                + x["native"]
                + sum(k["seconds"] for k in x["calls"]),
            )
        )
    require(not truth)
    write("books", rows, verify)
    write("overhead", general, verify)
    print("verified" if verify else "graded", len(rows), len(general))


if __name__ == "__main__":
    require(sys.argv[1:] in (["grade"], ["check"]))
    run(sys.argv[1] == "check")
