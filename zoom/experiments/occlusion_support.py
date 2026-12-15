"""Post hoc comparison to available human sentence annotations."""

from collections import Counter, defaultdict

import numpy as np

from src.edge_data import codes, inputs, items, row
from src.occlusion import THRESHOLD

from .edge_fit import margins


def ranking(value, hits):
    order = np.argsort(-value, kind="stable")
    at = int(np.flatnonzero(hits[order])[0]) + 1
    return (at == 1, at <= 3, 1 / at)


def evidence(target, index, n, offset):
    out = defaultdict(set)
    for r in target["labels"]:
        key = (offset + row(r["h"], r["t"], n)) * 96 + index[r["r"]]
        out[key].update(r.get("evidence") or [])
    return out


def evaluate(split, panel, ref, predictions, size=None):
    records = items(split)
    sources = inputs(split)
    ptr, raw = margins(split)
    groups = panel.group()
    expected = panel.raw > THRESHOLD
    ids = defaultdict(list)
    for z in np.flatnonzero(expected):
        ids[panel.keys[z]].append(z)
    col = panel.columns
    pos = panel.costs["sentence"][groups]
    occurrence = col["base.sub_gone"] + col["base.obj_gone"]
    methods = {
        "first": -pos,
        "mentions": occurrence,
        "both": col["base.both"],
        "focus": col["focus.mass"],
        "drift": np.abs(ref.true - panel.raw),
        "freeze": np.abs(ref.margins[0] - panel.raw),
        "change": ref.flips(panel).astype(float),
    }
    methods.update({"predict_" + k: v for k, v in predictions.items() if k != "margin"})
    kindex = {role: i for i, role in enumerate(codes())}
    summary = Counter()
    logs = []
    samples = {k: [] for k in methods}
    for i, record in enumerate(records[:size]):
        n = len(sources[i].entities)
        if record["title"] != sources[i].title:
            raise ValueError("Article order changed")
        tasks = evidence(record, kindex, n, ptr[i])
        for key, support in tasks.items():
            summary["truth"] += 1
            if not support:
                summary["no_label"] += 1
                continue
            summary["marked"] += 1
            if raw.ravel()[key] <= THRESHOLD:
                summary["undetected"] += 1
                continue
            summary["detected"] += 1
            selected = np.asarray(ids.get(key, ()), "i")
            if len(selected) < 2:
                summary["too_few"] += 1
                continue
            if not np.all(np.diff(pos[selected]) > 0):
                raise ValueError("More than one response for an omission")
            if not np.all(panel.costs["article"][groups[selected]] == i):
                raise ArithmeticError("Unaligned mention")
            hit = np.isin(pos[selected], list(support))
            if not hit.any():
                summary["no_available"] += 1
                continue
            if hit.all():
                summary["no_alternative"] += 1
                continue
            summary["accepted"] += 1
            summary["sentences"] += len(selected)
            summary["valid_marks"] += int(hit.sum())
            summary["flipped"] += int(methods["change"][selected].any())
            logs.append((i, len(selected), int(hit.sum())))
            for k, score in methods.items():
                samples[k].append(ranking(score[selected], hit))
    if not logs or summary["truth"] != sum(
        summary[k]
        for k in ("no_label", "undetected", "too_few", "no_available", "no_alternative", "accepted")
    ):
        raise ValueError("Empty or incomplete human review")
    address = np.asarray(logs)
    packed = {}
    table = []
    for k, data in samples.items():
        stats = np.asarray(data, "d")
        table.append(
            dict(
                method=k,
                n=len(stats),
                correct=int(stats[:, 0].sum()),
                top1=stats[:, 0].mean(),
                top3=stats[:, 1].mean(),
                mrr=stats[:, 2].mean(),
            )
        )
        packed[k] = np.column_stack(
            (
                np.bincount(address[:, 0], weights=stats[:, 0], minlength=len(records)),
                np.bincount(address[:, 0], minlength=len(records)),
            )
        )
    summary["chance"] = float((address[:, 2] / address[:, 1]).mean())
    summary["articles"] = len(np.unique(address[:, 0]))
    return dict(summary), table, packed
