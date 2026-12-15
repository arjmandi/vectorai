"""Keep gold and aliases out of the reader, recheck all sixteen columns with the public scorer."""

import csv
import hashlib
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import orjson
import pandas as pd

from src.alter import DIR, keys, records, verify
from src.alter_grade import compare, result, text_at_support
from src.data import RESULTS
from src.fact_live import wire
from src.twowiki import HOME

from .alter_run import arms, stream
from .common import write
from .fact_roster import stream as archived

SCRIPT = HOME / "judge" / "official_evaluation.py"
SHA = "763e82fa324affcb53b8c5db48cb5b3556668a7abe9cc97dd85f59aa3e766a3d"
MATCH = {
    "flow": ("sets", "fixed"),
    "local": ("localsets", "fixed"),
    "peak": ("final", "flow64-4_prior"),
    "fresh": ("final", "flow64-4"),
}
OFFICIAL = tuple(
    x + y for x in ("", "sp_", "evi_", "joint_") for y in ("em", "f1", "prec", "recall")
)


def audit(rows, outputs):
    verify(SCRIPT, SHA)
    truth = [
        {k: v for k, v in x.items() if k in ("_id", "answer", "supporting_facts", "evidences")}
        for x in rows
    ]
    response = {
        role: {x["_id"]: v[j] for x, v in zip(truth, outputs, strict=True)}
        for role, j in [("answer", 0), ("sp", 2), ("evidence", 3)]
    }
    if len(response["answer"]) != len(truth):
        raise ValueError("Nonunique records")
    with tempfile.TemporaryDirectory(dir=DIR) as tmp:
        tmp = Path(tmp)
        (tmp / "pred.json").write_bytes(orjson.dumps(response))
        (tmp / "gold.json").write_bytes(orjson.dumps(truth))
        p = subprocess.run(
            [sys.executable, "-E", "-s", str(SCRIPT.resolve()), "pred.json", "gold.json"],
            cwd=tmp,
            check=True,
            stdout=subprocess.PIPE,
            timeout=240,
        )
        score = orjson.loads(p.stdout)
    if set(score) != set(OFFICIAL):
        raise ArithmeticError("Wrong official metric")
    return score


def exact(arm, outputs, src):
    field, name = MATCH[arm]
    versions = archived("apr_dev", field)
    changed = 0
    answers = 0
    from src.twowiki import content_id

    for v, (qid, previous), x in zip(outputs, versions, src, strict=True):
        if qid != content_id(x["question"]):
            raise ArithmeticError("Clean row order")
        changed += int(wire(previous[name]) != orjson.dumps(v))
        answers += int(v[0] != previous[name][0])
    return dict(changed=changed, answers=answers)


def evaluate(name, rows, orig, refs, aliases, clean_text, tests):
    ids = [r["_id"] for r in rows]
    if ids != [r["_id"] for r in orig]:
        raise ArithmeticError("Unpaired source")
    anchors = [text_at_support(x) for x in rows]
    flags = np.array(
        [
            0 if x is None or y is None else (1 if x == y else -1)
            for x, y in zip(anchors, refs, strict=True)
        ]
    )
    changed_question = np.array(
        [a["question"] != b["question"] for a, b in zip(rows, orig, strict=True)]
    )
    raw_changed = np.array([a["answer"] != b["answer"] for a, b in zip(rows, orig, strict=True)])
    info = dict(
        panel=name,
        n=len(rows),
        question=int(changed_question.sum()),
        answer=int(raw_changed.sum()),
        same=int((flags == 1).sum()),
        different=int((flags < 0).sum()),
        missing=int((flags == 0).sum()),
        id_drift=sum(a["answer_id"] != b["answer_id"] for a, b in zip(orig, rows, strict=True)),
    )
    cases = np.array([r["type"] for r in orig])
    summary = []
    grade = []
    storage = {}
    for arm in tests:
        values = list(stream(name, arm))
        with (RESULTS / f"alter_{name}_run.csv").open() as f:
            recorded = next(r for r in csv.DictReader(f) if r["reader"] == arm)
        digest = hashlib.sha256()
        for v in values:
            digest.update(orjson.dumps(v) + b"\n")
        if digest.hexdigest() != recorded["sha256"]:
            raise OSError("Prediction file changed")
        if name == "clean":
            info.update({arm + "_" + k: v for k, v in exact(arm, values, orig).items()})
        base = clean_text[arm]
        stats = pd.DataFrame(
            [
                dict(**result(x, v, aliases), **compare(x, r, v[0], a))
                for x, r, v, a in zip(rows, orig, values, base, strict=True)
            ]
        )
        for k in (
            "em",
            "f1",
            "sp_em",
            "sp_f1",
            "evi_em",
            "joint_em",
            "joint_f1",
            "alias_em",
            "retain",
            "lost",
            "won",
            "stale",
            "both",
            "copy_em",
        ):
            storage[arm + "_" + k] = stats[k].to_numpy()
        official = audit(rows, values)
        for k in OFFICIAL:
            val = 100 * stats[k].mean()
            if abs(val - official[k]) > 0.00500000001:
                raise ArithmeticError((name, arm, k, val, official[k]))
            grade.append(
                dict(
                    panel=name,
                    reader=arm,
                    metric=k,
                    n=len(rows),
                    measured=val,
                    official=official[k],
                )
            )
        groups = {
            "all": np.ones(len(rows), bool),
            **{c: cases == c for c in sorted(set(cases))},
            "changed_key": stats.changed_key.to_numpy().astype(bool),
            "same_key": (stats.changed_key == 0).to_numpy(),
            "available": flags == 1,
            "missing": flags == 0,
        }
        for key, mask in groups.items():
            if mask.any():
                summary.append(
                    dict(
                        panel=name,
                        reader=arm,
                        group=key,
                        n=int(mask.sum()),
                        **stats[mask].mean().to_dict(),
                    )
                )
        print(
            name,
            arm,
            len(values),
            official["em"],
            official["f1"],
            round(stats.alias_em.mean() * 100, 3),
            flush=True,
        )
    write(f"alter_{name}_grade", summary)
    write(f"alter_{name}_verified", grade)
    write(f"alter_{name}_audit", [info])
    np.savez_compressed(RESULTS / f"alter_{name}_scores.npz", **storage)


def main(names):
    orig = records("clean")
    refs = [text_at_support(x) for x in orig]
    with zipfile.ZipFile(HOME / "april7.zip") as z, z.open("id_aliases.json") as f:
        aliases = {}
        for line in f:
            v = orjson.loads(line)
            aliases[v["Q_id"]] = set(v["aliases"] + v["demonyms"])
    clean_text = {arm: [x[0] for x in stream("clean", arm)] for arm in arms("clean")}
    for name in names:
        evaluate(
            name,
            orig if name == "clean" else records(name),
            orig,
            refs,
            aliases,
            clean_text,
            arms(name),
        )


if __name__ == "__main__":
    main([k for arg in sys.argv[1:] for k in keys(arg)])
