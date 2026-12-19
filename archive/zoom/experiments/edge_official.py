"""Verify aggregate scores independently using the pinned authors' evaluator."""

import csv
import json
import runpy
import tempfile
from contextlib import chdir
from pathlib import Path

import numpy as np

from src.data import RESULTS
from src.edge_data import DIR, VERSIONS, codes, digest, inputs, pairs

from .common import write

CHECK = "93d8b6fced8ba42524c51ace46ec6a69c1a16681a651b184677ccc40fe3997ea"
FIELDS = ["f1", "ign", "precision", "recall", "tail_f1", "tail_precision", "tail_recall"]
POSITIONS = (0, 2, 4, 5, 7, 12, 13)


def load_evaluator(run):
    meta = run / "meta"
    meta.mkdir(exist_ok=True)
    (meta / "rel2id.json").write_text(
        json.dumps({"NA": 0, **dict(zip(codes(), range(1, 97), strict=True))})
    )
    path = DIR / "evaluation.py"
    if digest(path) != CHECK:
        raise ValueError("Check upstream evaluator before executing")
    with chdir(run):
        return runpy.run_path(str(path))["official_evaluate_benchmark"]


def submission(issued, docs):
    names = codes()
    start = k = 0
    answer = []
    for doc in docs:
        n = len(doc.entities)
        h, t = pairs(n)
        limit = start + len(h) * 96
        while k < len(issued) and issued[k] < limit:
            j, r = divmod(int(issued[k]) - start, 96)
            answer.append(dict(title=doc.title, h_idx=int(h[j]), t_idx=int(t[j]), r=names[r]))
            k += 1
        start = limit
    if k != len(issued):
        raise ValueError("Unassigned prediction")
    return answer


def check(version, read, work, docs):
    files = ("train", "test")
    for src in files:
        name = f"{src}_revised" if version == "original" else f"re2docred_{src}_re"
        (work / f"{src}_data.json").symlink_to(DIR / (name + ".json"))
    (work / "train_distant.json").write_text("[]")
    with (RESULTS / f"edge_{version}_test.csv").open() as f:
        grades = {r["method"]: r for r in csv.DictReader(f) if r["view"] == "chosen"}
    out = []
    with np.load(RESULTS / f"edge_{version}_issued.npz") as issued:
        if set(issued.files) != set(grades):
            raise ValueError("Not all choices accounted for")
        for key in (
            "released",
            "adjusted",
            "context.direct",
            "context.field",
            "context.upper",
            "typed.upper",
        ):
            raw = submission(issued[key], docs)
            score = read(raw, str(work), "train_data.json", "test_data.json")
            actual = np.asarray([score[x] for x in POSITIONS])
            expected = np.asarray([float(grades[key][x]) for x in FIELDS])
            gap = float(np.max(np.abs(actual - expected)))
            if gap > 1e-12:
                raise ArithmeticError((version, key, actual, expected))
            r = dict(
                version=version,
                method=key,
                n=len(raw),
                gap=gap,
                **dict(zip(FIELDS, actual, strict=True)),
            )
            out.append(r)
            print(version, key, len(raw), gap, flush=True)
    return out


if __name__ == "__main__":
    docs = inputs("test")
    output = []
    with tempfile.TemporaryDirectory(dir=DIR) as tmp:
        root = Path(tmp)
        read = load_evaluator(root)
        for version in VERSIONS:
            dst = root / version
            dst.mkdir()
            output.extend(check(version, read, dst, docs))
    write("edge_official", output)
