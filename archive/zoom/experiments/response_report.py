"""Replay solver, writer and address effects using public anonymous question data."""

import sys

import numpy as np

from src.data import RESULTS
from src.novel_control_data import CAPS
from src.response_audit import BOOKS, SOLVERS, SOURCES, check
from src.response_display import methods
from src.response_score import changes, compare_best, groups, paired
from src.velocity_store import check_seals

from .novel_control_extended import join, panel, pools
from .response_io import emit, rows


def saved(stage):
    check(stage in ("rank", "short", "long"))
    with np.load(RESULTS / f"response_{stage}.npz", allow_pickle=False) as z:
        return dict(z)


def join_book(stage):
    here = saved(stage)
    before = join(panel(stage), panel("tail_" + stage))
    keep = np.isin(before["book"], BOOKS)
    prior = pools(before["labels"], before["groups"])["all_plain"]
    for k in ("book", "required", "eligible", "limit", "ceiling"):
        check(np.array_equal(before[k][keep], here[k]))
    before = {k: a if k in ("labels", "groups") else a[keep] for k, a in before.items()}
    joined = join(here, before)
    menu = groups(joined["labels"])
    menu["archive"] = len(here["labels"]) + prior
    menu["all"] = np.arange(len(joined["labels"]))
    check(len(menu["archive"]) == 322 and len(menu["all"]) == 612)
    return joined, menu


def subsets(rank):
    yield "all", np.ones(len(rank["book"]), dtype=bool)
    yield "four", rank["hops"] == 4


def rankings(rank):
    labels = rank["labels"]
    for part, mask in subsets(rank):
        summary = rank["values"][mask].sum(axis=0)
        for k, r in zip(labels, summary, strict=True):
            yield dict(
                record=k, part=part, n=int(mask.sum()), **dict(zip(rank["fields"], r, strict=True))
            )


def histories(rank):
    for stage, levels in CAPS.items():
        data = saved(stage)
        for tag, pick in subsets(rank):
            n = int(pick.sum())
            need = data["required"][pick, None, None]
            hits = data["hits"][pick]
            possible = (data["ceiling"][pick] == need[:, :, 0]).sum(0)
            raw = (hits == need).sum(0)
            recovered = (hits / need).sum(0)
            words = data["used"][pick].sum(0, dtype=np.int64)
            for i, k in enumerate(data["labels"]):
                for j, limit in enumerate(levels):
                    yield dict(
                        record=k,
                        part=tag,
                        n=n,
                        stage=stage,
                        cap=limit,
                        possible=int(possible[j]),
                        count=int(raw[i, j]),
                        fraction=recovered[i, j] / n,
                        words=words[i, j] / n,
                    )


def errors():
    rows0 = rows("response_read")
    for writer in SOURCES:
        for mode in SOLVERS:
            a = [r for r in rows0 if r["writer"] == writer and r["solver"] == mode]
            check(len(a) == 4 and tuple(int(x["book"]) for x in a) == BOOKS)

            def value(k, records=a):
                return sum(float(r[k]) for r in records)

            count = value("query_tokens") * 12
            check(count == 10912 * 12 and value("questions") == 406)
            yield dict(
                writer=writer,
                reader=mode,
                queries=406,
                tokens=10912,
                values=int(value("cells")),
                capped=int(value("capped")),
                max_gap=max(float(r["max_gap"]) for r in a),
                relative=float(np.sqrt(value("change2") / value("energy"))),
                mean_variation=value("variation") / count,
                rms_probability=float(np.sqrt(value("prob2") / value("cells"))),
            )


def pooling(rank):
    reference = groups(rank["labels"])
    reference["reference"] = np.arange(len(methods()), len(rank["labels"]))
    reference["all"] = np.arange(len(rank["labels"]))
    check(len(reference["reference"]) == 5 and len(reference["all"]) == 231)
    budgets = {k: join_book(k) for k in CAPS}
    for cluster in ("questions", "books"):
        for tag, mask in subsets(rank):
            w = paired(rank["book"], cluster, mask)
            shared = dict(cluster=cluster, part=tag, n=int(mask.sum()))
            for metric in ("any3", "complete8"):
                index = list(rank["fields"]).index(metric)
                x = rank["values"][mask, :, index]
                for r in compare_best(x, rank["labels"], reference, w, 1):
                    yield dict(**shared, stage="rank", outcome=metric, **r)
            for stage, (data, menu) in budgets.items():
                ok = (data["hits"][mask] == data["required"][mask, None, None]).astype("d")
                endpoints = [(str(limit), ok[:, :, i]) for i, limit in enumerate(CAPS[stage])]
                endpoints.append(("average", ok.mean(axis=2)))
                for label, x in endpoints:
                    family = 1 if label == "average" else len(CAPS[stage])
                    for r in compare_best(x, data["labels"], menu, w, family):
                        yield dict(**shared, stage=stage, outcome=label, **r)
            print(cluster, tag, "finished", flush=True)


def run(mode):
    check(mode in ("export", "verify", "replay"))
    check_seals(
        "RESPONSE-AUDIT-PLAN",
        "RESPONSE-GRADE-PLAN",
        "RESPONSE-READ-CODE",
        "RESPONSE-GRADED",
        "RESPONSE-READ",
        "RESPONSE-REPORT",
        "NOVEL-CONTROLS-PANELS",
        "NOVEL-CONTROLS-TAIL-PANELS",
    )
    if mode != "export":
        check_seals("RESPONSE-RESULTS")
    data = saved("rank")
    check(np.bincount(data["hops"]).tolist() == [0, 100, 105, 96, 105])
    check(np.array_equal(data["required"], data["hops"]))
    for label, source in (
        ("ranked", rankings(data)),
        ("budgets", histories(data)),
        ("numerics", errors()),
        (
            "changes",
            changes(data["labels"], data["values"], data["fields"], data["top"], data["book"]),
        ),
        ("groups", pooling(data)),
    ):
        computed = list(source)
        emit(label, computed, mode)
        print(mode, label, len(computed), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
