"""Independent checks after timing. Pair by document and keep both passes together."""

import csv
from collections import defaultdict

import numpy as np

from experiments.sole_check import READERS, source
from experiments.sole_grade import SPLIT
from experiments.sole_read import write
from src.clause_data import CACHE, RESULTS, read
from src.sheet_controls import CAPS
from src.sheet_grade import ballots
from src.sole_score import audit, report


def rows(name):
    with (RESULTS / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def times(model, b):
    grouped = defaultdict(list)
    for t in rows(f"sole_checks_{model}"):
        grouped[t["rule"]].append(t)
    wall = {}
    out = []
    draws = ballots(len(b))
    for k in ("general", "fast", "one"):
        a = grouped[k]
        if [(int(z["repeat"]), int(z["doc"])) for z in a] != [
            (r, d) for r in range(2) for d in range(len(b))
        ]:
            raise ValueError("Check repetitions")
        wall[k] = np.array([float(z["time"]) for z in a]).reshape(2, len(b))
        v = (draws @ wall["general"].sum(0)) / (draws @ wall[k].sum(0))
        out.append(
            dict(
                model=model,
                rule=k,
                first=wall[k][0].sum(),
                second=wall[k][1].sum(),
                mean=wall[k].sum() / 2,
                ratio=wall["general"].sum() / wall[k].sum(),
                lo=np.quantile(v, 0.025),
                hi=np.quantile(v, 0.975),
                failed=sum(int(z["failed"]) for z in a[: len(b)]),
                gap=max(float(z["gap"]) for z in a),
                changed=sum(int(z["changed"]) for z in a[: len(b)]),
                positions=sum(int(z["edits"]) for z in a[: len(b)]),
                discrepancy=max(float(z["error"]) for z in a),
            )
        )
    return out


def evaluate(model, b):
    x, previous = source("test", model)
    with np.load(CACHE / "menu" / f"{model}-test.npz") as f:
        baseline = dict(zip(f["methods"], f["displays"], strict=True))
    offered = dict(
        path=previous["path_0.5"],
        locked=previous["independent_0.5"],
        joint=baseline["joint"],
        split=baseline[SPLIT],
    )
    for k in ("general", "fast", "one"):
        offered[k] = np.load(CACHE / f"check-{model}-{k}.npy")
    for previous_label, name in (("path_0.5", "path"), ("independent_0.5", "locked")):
        verified = offered[name].copy()
        for row in rows("sole_repair"):
            if row["part"] == "test" and row["model"] == model and row["method"] == previous_label:
                d = int(row["doc"])
                verified[:, b.rows[d]] = np.load(
                    CACHE / f"check-test-{model}-{d}-{previous_label}.npy"
                )
        offered["checked_" + name] = verified
    masks = np.stack(list(offered.values()))
    if np.any(masks[:, :-1] & ~masks[:, 1:]):
        raise ValueError("Lost a quotation")
    answer = b.marks(release=True)
    records = []
    for i, r in enumerate(b.rows):
        v = masks[:, :, r]
        if np.any(v @ b.words[r] > CAPS):
            raise ValueError("Exceeded word allowance")
        records.append(audit(answer.marked[r], answer.tag[i], x["guess"][i], b.cues[r], v))
    n, hits, _ = map(np.stack, zip(*records, strict=True))
    contrast = [
        (m, ref) for m in ("path", "one", "checked_path") for ref in list(offered) if ref != m
    ]
    return report(n, hits, list(offered), ballots(len(b)), CAPS, contrast, model)


if __name__ == "__main__":
    b = read("test")
    write("sole_wall", [s for model in READERS for s in times(model, b)])
    a, d = zip(*(evaluate(m, b) for m in READERS), strict=True)
    write("sole_check_score", [s for t in a for s in t])
    write("sole_check_diff", [s for t in d for s in t])
