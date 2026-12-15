"""Independent check against the published RE-QA evaluator on a version-locked local copy."""

import hashlib
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

from src.absence import HOME, flags, measure
from src.data import RESULTS

from .absence_data import entries, first, fixed, lines
from .absence_grade import decisions
from .absence_offer import load
from .common import write

URL = "https://nlp.cs.washington.edu/zeroshot/evaluate.py"
DIGEST = "0dddce57632a028c8813c80c3bff8452641cb4321e5f5d108dbb1b48ad51a4d2"


def evaluator():
    path = HOME / "evaluate.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Check published evaluator")
    spec = importlib.util.spec_from_file_location("published_zre", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check():
    oracle = evaluator()
    golds = [(), ("d", "e"), ("La", "La"), ("New York",), ("Š Š",), ("the", "and"), ("«…»",)]
    options = [
        "a",
        "the",
        "and",
        "New, York!",
        "York New",
        "d and e",
        "D-E",
        "new",
        "La",
        "š",
        "''",
        "«…»",
    ]
    scores = []
    for gold in golds:
        for response in options:
            data = flags(gold, response)
            assert tuple(oracle.score(set(gold), response)) == data
            scores.append(data)
    mat = np.array(scores)
    got = measure(*map(int, mat.sum(0)), len(mat))
    ref = oracle.aprf([["", x] for x in mat])
    assert np.allclose([got[k] for k in ("precision", "recall", "f1")], ref)
    print("evaluator", len(mat), flush=True)


def validate(ref, gold, pred, want):
    if any("\n" in x or "\r" in x for x in pred):
        raise ValueError("Unexpected newline")
    target = gold.parent / "answer.txt"
    target.write_text("".join(p + "\n" for p in pred), encoding="utf-8")
    if len(target.read_text(encoding="utf-8").split("\n")) != len(pred) + 1:
        raise ValueError("Wrong number of answers")
    result = ref.read_results(str(gold), str(target))
    err = np.max(np.abs(want - result))
    if err > 1e-12:
        raise ArithmeticError(("Scores differ", err))
    return dict(
        n=len(pred),
        precision=result[0],
        recall=result[1],
        f1=result[2],
        diff=err,
        digest=hashlib.sha256(target.read_bytes()).hexdigest(),
    )


def source(mode, directory):
    g = Path(directory) / "test.tsv"
    p = fixed("test") if mode == "closed" else first(mode, "test")
    g.write_bytes(b"".join(lines(p)))
    return g


def run(mode):
    oracle = evaluator()
    examples = list(entries(mode, "test"))
    decisions_ = decisions(mode)
    summaries = []
    with (
        np.load(RESULTS / f"absence_{mode}_paired.npz") as arrays,
        tempfile.TemporaryDirectory(dir=HOME) as tmp,
    ):
        gold = source(mode, tmp)
        for key, d in decisions_.items():
            if key != d.writer and key not in ("previous_tuned", "many_single", "flow_many_single"):
                continue
            parts = load(mode, "test", d.writer)
            output = [
                v.answer(t.text, d.cut, d.key, d.many) for v, t in zip(parts, examples, strict=True)
            ]
            grade = measure(*map(int, arrays[key][:, :4].sum(0)), len(parts))
            expected = np.array([grade[k] for k in ("precision", "recall", "f1")])
            s = validate(oracle, gold, output, expected)
            summaries.append(dict(fold=mode, method=key, **s))
    print(mode, max(s["diff"] for s in summaries), len(summaries), flush=True)
    write(f"absence_{mode}_judge", summaries)


if __name__ == "__main__":
    check()
    for arg in sys.argv[1:]:
        run("closed" if arg == "closed" else int(arg))
