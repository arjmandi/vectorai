"""Independent request reconstruction, exact labels and exhaustive release diagnostics."""

import csv
import hashlib
import json
import sys
from collections import Counter
from fractions import Fraction

import numpy as np
import pandas as pd

from src.cube import parents
from src.cube_diagnose import inspect
from src.cube_inputs import job
from src.data import RESULTS, key
from src.finish_contract import validate

from .common import score, tokens, write
from .cube_inputs import inputs, panel
from .turn_generate import BASE, load_work
from .turn_inputs import answers
from .turn_score import unknown


def exact_score(text, ref):
    abstain = unknown(text)
    p, t = tokens(text), tokens(ref)
    if abstain:
        return 0, Fraction(0), 1
    common = sum((Counter(p) & Counter(t)).values())
    v = Fraction(2 * common, len(p) + len(t)) if p and t else Fraction(0)
    expected = score(text, [ref])
    if expected != (int(p == t), float(v)):
        raise ArithmeticError("Inconsistent normalized overlap")
    return expected[0], v, 0


def check_csv(path, expected):
    with path.open(newline="") as stream:
        for x, y in zip(csv.DictReader(stream), expected, strict=True):
            if x != {k: str(v) for k, v in y.items()}:
                raise ValueError("Manifest differs from independently reproduced requests")


def checked(phase):
    name = job(phase)
    requests, digest = load_work(name)
    data = json.loads((BASE / (name + "-outputs.json")).read_bytes())
    if data["digest"] != digest or not data["setup"] > 0:
        raise ValueError("Bad responses")
    census, receipts, raw = inputs(phase)
    check_csv(RESULTS / f"cube_{phase}_panel.csv", census)
    check_csv(RESULTS / f"cube_{phase}_inputs.csv", receipts)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Non-reproducible request")
    index = {x.key: x for x in panel(phase)[0]}
    if len(index) != len(requests):
        raise ValueError("Duplicated or missing questions")
    for req, result in zip(requests, data["records"], strict=True):
        validate(req, result)
        case = index.pop(result["item"])
        obs = {int(r["role"]): r for r in result["results"]}
        if set(obs) != set(range(16)):
            raise ValueError("Missing or repeated exposure")
        yield case, [obs[j] for j in range(16)]
    if index:
        raise ValueError("Unreturned question")


def describe(phase):
    labels = answers()
    rows, summaries, proofs, expansions, effects = [], [], [], [], []
    for case, obs in checked(phase):
        base = dict(book=case.book, item=case.key)
        ref = labels[case.question]
        v = []
        answers_here = []
        for mask, x in enumerate(obs):
            txt = x["text"]
            em, value, abstain = exact_score(txt, ref)
            answers_here.append(txt)
            v.append(value)
            record = dict(
                **base,
                mask=mask,
                size=mask.bit_count(),
                slot=x["slot"],
                numerator=value.numerator,
                denominator=value.denominator,
                f1=float(value),
                em=em,
                abstain=abstain,
                digest=key(txt),
                length=len(txt.split()),
                tokens=x["tokens"],
                generated=x["generated"],
                capped=int(x["generated"] == 80),
                seconds=x["seconds"],
                first=x["first"],
                prepare=x["prepare"],
                peak=x["peak"],
            )
            rows.append(record)
        summary, cert, fits = inspect(tuple(v))
        summaries.append(dict(**base, strings=len(set(answers_here)), **summary))
        proofs.append(dict(**base, **cert))
        expansions.extend(dict(**base, **r) for r in fits)
        for t in range(1, 16):
            for s in parents(t):
                gain = v[t] - v[s]
                effects.append(
                    dict(
                        **base,
                        before=s,
                        after=t,
                        size=t.bit_count(),
                        letter=(s ^ t).bit_length(),
                        unchanged=int(answers_here[s] == answers_here[t]),
                        normalized=int(tokens(answers_here[s]) == tokens(answers_here[t])),
                        better=int(gain > 0),
                        tied=int(gain == 0),
                        worse=int(gain < 0),
                        gain=float(gain),
                        absolute=float(abs(gain)),
                    )
                )
    return rows, summaries, proofs, expansions, effects


def report(phase):
    name = f"cube_{phase}_"
    output = describe(phase)
    names = ("responses", "questions", "witnesses", "orders", "changes")
    for label, rows in zip(names, output, strict=True):
        write(name + label, sorted(rows, key=lambda x: x["item"]))
    a, q, _, z, e = (pd.DataFrame(items) for items in output)
    levels = []
    for k, part in a.groupby("size"):
        g = part.groupby("item").f1
        levels.append(
            dict(
                size=k,
                questions=len(q),
                calls=len(part),
                mean=part.f1.mean(),
                worst=g.min().mean(),
                best=g.max().mean(),
                em=part.em.mean(),
                choices_em=part.groupby("item").em.max().mean(),
                abstain=part.abstain.mean(),
                tokens=part.tokens.mean(),
                generated=part.generated.mean(),
                seconds=part.seconds.mean(),
                seconds_sum=part.seconds.sum(),
                capped=part.capped.sum(),
                peak=part.peak.max(),
                first=part["first"].mean(),
                setup=part.prepare.mean(),
            )
        )
    write(name + "levels", levels)
    stat = []
    for (count, letter), part in e.groupby(["size", "letter"]):
        stat.append(
            dict(
                size=count,
                letter=letter,
                calls=len(part),
                **part[["unchanged", "normalized", "better", "tied", "worse"]].sum().to_dict(),
                gain=part.gain.mean(),
                absolute=part.absolute.mean(),
            )
        )
    write(name + "omissions", stat)
    avg = []
    total = z[z.degree > 0].energy.sum()
    for k, part in z.groupby("degree"):
        avg.append(
            dict(
                degree=k,
                scalars=int(part.scalars.iloc[0]),
                energy=part.energy.mean(),
                mse=part.mse.mean(),
                rmse=np.sqrt(part.mse.mean()),
                unexplained=part.mse.sum() / total if total else 0,
                invalid=part.invalid.sum(),
                accurate=part.match.sum(),
                maximum=part.max_error.max(),
            )
        )
    write(name + "precision", avg)
    print(phase, len(q), len(a), len(e), round(a.seconds.sum(), 2), round(a.peak.max(), 3), "GB")
    print(pd.DataFrame(levels)[["size", "mean", "best", "tokens", "seconds"]])
    print(q[["full_wins", "full_loses", "all_monotone", "any_path", "best_path"]].sum())
    print(q[["mono_error", "path_error", "nesting_regret", "nesting_sum"]].mean())


if __name__ == "__main__":
    report(sys.argv[1])
