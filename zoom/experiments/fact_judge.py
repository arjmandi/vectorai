"""Verify aggregate answers, sentences, relations and joint scores with the authors' evaluator."""

import hashlib
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import orjson
import pandas as pd

from src.data import RESULTS
from src.twowiki import HOME, rows, separated

from .common import write
from .fact_invariants import eligible_ids
from .fact_roster import stream
from .two_titles import december, selected

LABEL = "209e761834d1ce055856fc11072c0a5aab47601d"
DIGEST = "bb491041dd107e2d47dcd38cb2002d51ba8db98d1c10d0e7d754204c99c1bfea"
URL = f"https://raw.githubusercontent.com/Alab-NII/2wikimultihop/{LABEL}/2wikimultihop_evaluate_v1.1.py"
SCRIPT = HOME / "judge" / "evaluate.py"


def verify():
    if not SCRIPT.is_file():
        raise FileNotFoundError(f"Put {URL} at {SCRIPT} after review, with one trailing newline")
    if hashlib.sha256(SCRIPT.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Check official grader version")


def run(edition, save, items, targets):
    release, use = edition.split("_")
    if release not in ("dec", "apr") or use not in ("probe", "control", "dev"):
        raise ValueError(edition)
    reader, archive, file = (
        (rows, "april7.zip", "id_aliases.json")
        if release == "apr"
        else (december, "dec.zip", "data_ids/id_aliases.json")
    )
    with zipfile.ZipFile(HOME / archive) as f:
        (save / "id_aliases.json").write_bytes(f.read(file))
    truth = []
    answers = {k: dict(answer={}, sp={}, evidence={}) for k in items}
    predictions = iter(targets)
    for entry in reader("dev" if use == "dev" else "train"):
        q, _ = separated(entry)
        if not selected(q, use):
            continue
        entry.pop("context")
        truth.append(eligible_ids(entry, use))
        h, records = next(predictions)
        if q.qid != h:
            raise ValueError("Check ordering")
        for method in items:
            text, _spans, titles, triples, _, _ = records[method]
            for label, v in (("answer", text), ("sp", titles), ("evidence", triples)):
                answers[method][label][entry["_id"]] = v
    if next(predictions, None) is not None:
        raise ArithmeticError("Unexpected rows")
    (save / "gold.json").write_bytes(orjson.dumps(truth))
    for k, out in answers.items():
        if len(out["answer"]) != len(truth):
            raise ValueError("Duplicate dataset id")
        (save / "proposals.json").write_bytes(orjson.dumps(out))
        command = [
            sys.executable,
            "-E",
            "-s",
            str(SCRIPT.resolve()),
            "proposals.json",
            "gold.json",
            "id_aliases.json",
        ]
        result = subprocess.run(command, cwd=save, check=True, stdout=subprocess.PIPE, timeout=240)
        score = orjson.loads(result.stdout)
        yield k, len(truth), score


def check(edition, label, methods):
    verify()
    table = pd.read_csv(RESULTS / f"fact_{edition}_{label}.csv")
    values = table[table.group == "all"].set_index("method")
    records = []
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        for method, n, score in run(edition, Path(tmp), methods, stream(edition, label)):
            if len(score) != 16:
                raise ValueError("Expected 16 metrics")
            for key, official in score.items():
                measured = float(values.loc[method, key]) * 100
                if abs(measured - official) > 0.0050000001 or n != values.loc[method, "n"]:
                    raise ArithmeticError((method, key, measured, official, n))
                records.append(
                    dict(
                        name=edition,
                        run=label,
                        method=method,
                        metric=key,
                        n=n,
                        measured=measured,
                        official=official,
                    )
                )
            print(edition, label, method, n, "all scores agree to published rounding", flush=True)
    write(f"fact_{edition}_{label}_verified", records)


if __name__ == "__main__":
    check(sys.argv[1], sys.argv[2], sys.argv[3:])
