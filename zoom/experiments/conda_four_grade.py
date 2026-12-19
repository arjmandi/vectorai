"""Restore all original decisions. Do not mix complete and incomplete groups."""

import hashlib
import sys

import numpy as np

from src.conda_four import MEASURES, check, check_records, evaluate, paired, projected, tables
from src.conda_split import WIDTHS
from src.data import RESULTS
from src.lantana_options import MAIN, MENU, chosen, policies
from src.myrtle_grade import joined
from src.palmetto_grade import BASE
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .lantana_grade import prior
from .palmetto_inputs import commit

LOCKS = (
    "CONDA-SPLITS-PLAN",
    "CONDA-SPLITS-CODE",
    "CONDA-SPLITS-INPUTS",
    "CONDA-SPLITS-MAPPED",
    "CONDA-SPLITS-SCORED",
    "CONDA-FOUR-PLAN",
    "CONDA-FOUR-CODE",
    "LANTANA-CHOSEN",
    "LANTANA-GRADED",
    "LANTANA-GRADE-CODE",
    "LANTANA-GRADE-CORE",
    "LANTANA-TEST-VOTES",
    "LANTANA-FIT-CORE",
)
FILE = RESULTS / "conda_four_passages.npz"


def predictions():
    from src.begonia_grade import arrange
    from src.clover_store import reopen
    from src.jonquil import Inputs
    from src.lavender import ADAPTERS

    from . import (
        begonia_decide,
        calendula_fit,
        hibiscus_fit,
        jonquil_read,
        lantana_fit,
        lavender_fit,
        lobelia_read,
        myrtle_grade,
        palmetto_fit,
    )

    yield "lantana", lantana_fit.opened("test")["votes"]
    yield "palmetto", palmetto_fit.opened("test")["votes"]
    values = np.stack([lobelia_read.read(k, "test") for k in lobelia_read.ARMS], axis=2)
    yield "lobelia", values.argmax(-1)
    del values
    yield "canonical", hibiscus_fit.predictions("canonical", "test")["votes"]
    data = calendula_fit.read()["votes"]
    yield "begonia", arrange(begonia_decide.served(), data, calendula_fit.names())[0]
    yield "calendula", data.reshape(len(data), 4, -1)
    del data
    yield "archive", hibiscus_fit.predictions("archive", "test")["votes"]
    p = Inputs.load("test")
    votes = np.stack([jonquil_read.read("test", m, p).argmax(-1) for m in ADAPTERS], axis=-1)
    yield "jonquil", votes.transpose(0, 2, 1, 3).reshape(len(votes), 4, -1)
    del votes, p
    yield "myrtle", myrtle_grade.votes()
    for model in ("bluebell", "daisy"):
        yield model, reopen(model, "test")[1]
    yield "lavender", lavender_fit.archive("test")[1]


def books():
    with np.load(RESULTS / "lantana_passages.npz") as z:
        a = {k: z[k] for k in BASE}
    sources = [(policies(), a), *prior()]
    names, counts = joined(sources)
    picked = chosen(table("lantana_choice"))
    eligible = [j for j, r in enumerate(MENU) if r.eligible("direct")] + list(
        range(len(MENU), len(names))
    )
    check(len(eligible) == 3057 and picked["direct"] in eligible and picked[MAIN] not in eligible)
    check(counts.shape == (700, 7))
    return (
        sources,
        names,
        {"gradient": [picked[MAIN]], "direct": [picked["direct"]], "strongest": eligible},
    )


def measure(act):
    from src.clover_grade import aggregate

    from .conda_split_source import load

    raw = load(0)
    layout = tables(raw)
    check(layout["index"].shape == (1402, 4))
    check(layout["count"].sum(axis=0).tolist() == [7240] + [1402] * 4)
    sources, names, _ = books()
    blocks = []
    checks = []
    for (tag, y), (methods, ref) in zip(predictions(), sources, strict=True):
        check(y.shape == (len(raw), 4, len(methods)), tag)
        check(y.dtype.kind in "iu", tag)
        votes = y.astype("u1")
        check(np.array_equal(votes, y))
        # Verify all 7 original rules, on all passages, before changing denominators.
        for start in range(0, len(methods), 64):
            cut = slice(start, start + 64)
            a = aggregate(raw, votes[:, :, cut])
            check(np.array_equal(a["count"], ref["count"]))
            check(np.array_equal(a["values"], ref["values"][:, :, cut, :]), tag)
            check(np.array_equal(a["all_three"], ref["all_three"][:, cut, :]), tag)
        x = evaluate(layout, votes)
        check(np.array_equal(x[:, :, :, 0], ref["values"][:, 1:, :, 0]))
        check(np.array_equal(x[:, :, :, 1], ref["values"][:, 1:, :, 3]))
        if act == "verify":
            check(np.array_equal(x, check_records(raw, votes)))
        checks.append(
            dict(
                family=tag,
                methods=len(methods),
                cases=len(raw),
                complete=1402,
                restored=votes.size,
                sha=hashlib.sha256(votes.tobytes()).hexdigest(),
                outcomes=hashlib.sha256(x.tobytes()).hexdigest(),
            )
        )
        blocks.append(x)
        print(tag, act, votes.shape, flush=True)
    data = dict(values=np.concatenate(blocks, axis=2), count=layout["count"], names=np.array(names))
    if act == "verify":
        check(FILE.is_file())
    save(FILE, data)
    commit("conda_four_restored", checks, act)


def report(act):
    check_seals("CONDA-FOUR-PANELS")
    if act != "export":
        check_seals("CONDA-FOUR-RESULTS")
    sources, names, menu = books()
    with np.load(FILE) as z:
        check(z["names"].tolist() == names)
        values = z["values"]
        counts = z["count"]
    check(counts.shape == (700, 5) and counts.sum(0).tolist() == [7240] + [1402] * 4)
    base = sources[0][1]["count"]
    check(np.array_equal(counts[:, 0], base[:, 0]) and np.array_equal(counts[:, 1], base[:, 3]))
    for j, k in enumerate([0, 3]):
        old = np.concatenate([q["values"][:, 1:, :, k] for _, q in sources], axis=2)
        check(np.array_equal(old, values[..., j]))
    del sources, old
    folds = np.array([int(r["fold"]) for r in table("conda_split_map")])
    stats = projected(counts, values, folds, names, menu)
    match = table("conda_split_totals")
    for item in stats:
        if item["metric"] in MEASURES[:2]:
            role = item["role"] if item["role"] != "strongest" else "previous"
            (row,) = [
                r
                for r in match
                if r["role"] == role
                and int(r["width"]) == item["width"]
                and r["metric"] == item["metric"]
            ]
            check(
                int(row["total"]) == item["correct"]
                and float(row["equal_pct"]) == item["equal_pct"]
            )
    results = paired(counts, values, menu)
    for r in results:
        gap = []
        for w in WIDTHS:
            p = {
                i["role"]: i["pct"] for i in stats if i["metric"] == r["metric"] and i["width"] == w
            }
            gap.append(p["gradient"] - p[r["against"]])
        wanted = np.mean(gap) if r["width"] == "mean" else gap[WIDTHS.index(r["width"])]
        check(abs(r["delta"] - wanted) < 1.0e-10)
    commit("conda_four_scores", stats, act)
    commit("conda_four_paired", results, act)


def run(job, act):
    check(job in ("measure", "report") and act in ("export", "verify"))
    check_seals(*LOCKS)
    if job == "measure":
        measure(act)
    else:
        report(act)


if __name__ == "__main__":
    run(*sys.argv[1:])
