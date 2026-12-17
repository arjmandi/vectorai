"""Open only the fitting marks and measure error relative to candidate answers."""

import json

import numpy as np

from src.data import RESULTS
from src.guten import WIDTHS, Shelf, center
from src.guten_features import SOURCES, feature_rows
from src.guten_subject import Subject
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_capture import load
from .guten_data import ROOT, catalog, inputs, require
from .guten_marks import attach, labels, positions, verify_window


def targets(meta, group):
    book = inputs(meta)
    marks = attach(group[int(meta["book"])], book)
    shelf = Shelf.build(book.chunks)
    spans = [positions(shelf, r) for r in marks]
    task = Subject(shelf.n, tuple(spans))
    return shelf, marks, task


def target_file(meta):
    require(meta["split"] == "train")
    return ROOT / (meta["book"] + "-target.json")


def stored(meta):
    require(meta["split"] == "train")
    data = json.loads(target_file(meta).read_bytes())
    require(data["input"] == meta["input"] and data["book"] == meta["book"])
    return Subject(
        int(meta["words"]), tuple([tuple(v) for v in group] for group in data["matches"])
    )


def explore():
    check_seals(
        "GUTEN-PLAN",
        "GUTEN-FORECAST",
        "GUTEN-FEATURES",
        "GUTEN-MATCH",
        "GUTEN-SUBJECT",
        "GUTEN-OBSERVATIONS",
    )
    group = labels("train")
    rows = []
    records = []
    dist = []
    require(not (RESULTS / "guten_learning.csv").exists())
    for meta in catalog("train"):
        shelf, marks, task = targets(meta, group)
        _, data = load(meta)
        p = target_file(meta)
        b = json.dumps(dict(input=meta["input"], book=meta["book"], matches=task.spans)).encode()
        if p.exists():
            require(p.read_bytes() == b)
        else:
            p.write_bytes(b)
        require(stored(meta) == task)
        n = len(marks)
        widths = task.width()
        v = task.fits().sum(0)
        first = dict(
            book=meta["book"],
            n=n,
            sha=digest(p),
            empty=sum(not r.target for r in marks),
            absent=int((widths > shelf.n).sum()),
            multiple=sum(len(m) > 1 for m in task.spans),
            short=v[0],
            middle=v[1],
            long=v[2],
        )
        candidate = task.parent_hit(data["parent"])
        detail = dict(parent=int(candidate.any(-1).sum()))
        q = np.arange(n)
        for model in SOURCES:
            x = feature_rows(data, model)
            active, offset, hits = task.events(data, x.anchor)
            if model == "all":
                detail.update(midpoint=int(active.any(-1).sum()), locations=int(active.sum()))
                dist.append(offset[active])
                for i, (needed, r) in enumerate(zip(widths, marks, strict=True)):
                    records.append(
                        dict(
                            book=meta["book"],
                            request=i,
                            occurrences=len(task.spans[i]),
                            length=r.length,
                            required=needed if needed <= shelf.n else -1,
                            first_core=int(active[i].argmax()) + 1 if active[i].any() else 0,
                        )
                    )
            if model not in ("initial", "all"):
                continue
            loc = center(x.anchor, shelf.n)
            indexes = {"first": np.zeros(n, int)}
            if model == "all":
                indexes.update(
                    {
                        name: data["reply_" + name].argmax(1)
                        for name in ("margin", "raw", "cross", "modern")
                    }
                )
            for name, j in indexes.items():
                points = hits[q, j]
                for i, k in enumerate(j):
                    for z, (u, w) in enumerate(zip(loc[i, k], WIDTHS, strict=True)):
                        require(
                            points[i, z] == verify_window(shelf, u, u + w, marks[i], task.spans[i])
                        )
                for w, c in zip(WIDTHS, points.sum(0), strict=True):
                    detail[f"{model}_{name}_{w}"] = int(c)
            for w, c in zip(WIDTHS, hits.any(1).sum(0), strict=True):
                detail[f"{model}_any_{w}"] = int(c)
        rows.append(first | detail)
    require(len(rows) == 24 and len(records) == 720)
    write("guten_learning", rows)
    write("guten_train_lengths", records)
    print(
        "counts",
        {k: sum(int(r[k]) for r in rows) for k in rows[0] if k not in ("book", "sha")},
        flush=True,
    )
    offsets = np.concatenate(dist)
    quantiles = np.array([0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1])
    v = offsets[:, 1] - offsets[:, 0]
    table = []
    for p in quantiles:
        a, b = np.quantile(offsets, p, axis=0)
        table.append(dict(percentile=p, first=a, last=b, length=np.quantile(v, p)))
    print("error", np.quantile(np.column_stack((offsets, v)), quantiles, axis=0))
    write("guten_train_offsets", table)


if __name__ == "__main__":
    explore()
