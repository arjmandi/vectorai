"""Replay the source-side and question-side attribution with numerical panels alone."""

import sys

import numpy as np

from src.data import RESULTS
from src.novel_control_data import CAPS
from src.response_audit import BOOKS, check
from src.response_cross import budget, menu
from src.response_full_score import combine_status, effects, routes
from src.response_score import paired
from src.velocity_store import check_seals

from .response_full_display import summaries
from .response_io import emit, rows
from .response_report import rankings, saved, subsets


def load():
    out = {}
    for s in ("rank", *CAPS):
        with np.load(RESULTS / f"response_full_{s}.npz", allow_pickle=False) as z:
            out[s] = dict(z)
    a = out["rank"]
    check(len(a["book"]) == 406 and np.bincount(a["hops"]).tolist() == [0, 100, 105, 96, 105])
    check(np.array_equal(a["hops"], a["required"]) and tuple(np.unique(a["book"])) == BOOKS)
    for s in CAPS:
        q = out[s]
        check(np.array_equal(q["book"], a["book"]) and np.array_equal(q["required"], a["required"]))
        check(q["eligible"].all() and (q["hits"] <= q["ceiling"][:, None, :]).all())
        check((q["used"] <= q["limit"][:, None, :]).all())
        for k in ("hits", "used", "count"):
            check((np.diff(q[k].astype("i"), axis=2) >= 0).all())
    return out


def detailed(data):
    rank = data["rank"]
    for b in BOOKS:
        for part, scope in subsets(rank):
            idx = scope & (rank["book"] == b)
            if not idx.any():
                continue
            hits = rank["values"][idx].sum(axis=0)
            for label, y in zip(rank["labels"], hits, strict=True):
                yield dict(
                    book=b,
                    part=part,
                    record=label,
                    n=int(idx.sum()),
                    **dict(zip(rank["fields"], y, strict=True)),
                )


def histories(data):
    for stage, levels in CAPS.items():
        d = data[stage]
        for tag, pick in subsets(data["rank"]):
            n = int(pick.sum())
            need = d["required"][pick, None, None]
            hits = d["hits"][pick]
            possible = (d["ceiling"][pick] == need[:, :, 0]).sum(0)
            raw = (hits == need).sum(0)
            recovered = (hits / need).sum(0)
            words = d["used"][pick].sum(0, dtype=np.int64)
            for i, k in enumerate(d["labels"]):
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


def compare_all(mixed, masks, owner):
    for cluster in ("questions", "books"):
        for tag, mask in masks:
            weight = paired(owner, cluster, mask)
            for s, panel in mixed.items():
                for delta in effects(s, panel, mask, weight):
                    yield dict(cluster=cluster, scope=tag, n=int(mask.sum()), **delta)
            print(cluster, tag, "checked", flush=True)


def audit_receipts():
    info = rows("response_full_teacher")
    billing = []
    check(len(info) == 48 and sum(int(r["total_pairs"]) for r in info) == 892487319216)
    for b in BOOKS:
        refs = [r for r in info if int(r["book"]) == b]
        check([int(x["head"]) for x in refs] == list(range(12)))
        first = refs[0]
        sizes = {k: int(first[k]) for k in ("positions", "tokens", "paragraphs")}
        for r in refs:
            check(all(int(r[k]) == v for k, v in sizes.items()))
            check(max(float(v) for k, v in r.items() if k.startswith("delta_")) < 1e-8)
        billing.extend(dict(book=b, record=m.name(), **budget(m, **sizes)) for m in menu())
    emit("full_components", billing, "verify")
    energy = [
        {
            k: v
            if k in ("method", "part")
            else (int(v) if k in ("book", "n", "distinct") else float(v))
            for k, v in row.items()
        }
        for row in rows("response_full_energy")
    ]
    emit("full_pooled", list(summaries(energy)), "replay")


def run(act):
    check(act in ("export", "verify", "replay"))
    check_seals(
        "RESPONSE-FULL-PLAN",
        "RESPONSE-FULL-CROSS-PLAN",
        "RESPONSE-FULL-RUN-PLAN",
        "RESPONSE-FULL-TEACHER",
        "RESPONSE-FULL-CODE",
        "RESPONSE-FULL-DISPLAY",
        "RESPONSE-FULL-DISPLAY-AGAIN",
        "RESPONSE-FULL-DISPLAY-CODE",
        "RESPONSE-FULL-GRADED",
        "RESPONSE-FULL-GRADE-CODE",
        "RESPONSE-FULL-REPORT",
        "RESPONSE-GRADED",
        "RESPONSE-REPORT",
        "RESPONSE-READ-CODE",
        "RESPONSE-AUDIT-CORE",
    )
    if act != "export":
        check_seals("RESPONSE-FULL-RESULTS")
    audit_receipts()
    data = load()
    mixed = {s: combine_status(v, saved(s), s) for s, v in data.items()}
    masks = list(subsets(data["rank"]))
    for label, source in (
        ("ranked", rankings(data["rank"])),
        ("books", detailed(data)),
        ("budgets", histories(data)),
        ("bounds", routes(mixed, masks)),
        ("effects", compare_all(mixed, masks, data["rank"]["book"])),
    ):
        computed = list(source)
        emit("full_" + label, computed, act)
        print(act, label, len(computed), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
