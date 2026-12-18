"""Verify unpaid features by reading isolated unmarked queries twice."""

import sys

import numpy as np

from src import mango, nectarine, quince
from src.data import squad
from src.guten import check
from src.pansy import HOME, STAGES, features, path, subsets, tag
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import tokens, write


def run(stage, action):
    check(stage in STAGES and action in ("export", "verify"))
    base = "PANSY-" + stage.upper() + "-INPUT"
    check_seals(
        "PANSY-PLAN",
        "PANSY-FIT-PLAN",
        "PANSY-CORE",
        "PANSY-INPUT-CODE",
        "MANGO-CORE",
        "NECTARINE-CORE",
        "QUINCE-CORE",
    )
    if action == "verify":
        check_seals(base)
    data = squad(stage)
    d = mango.reopen(stage)
    q = quince.reopen(stage)
    aux = nectarine.reopen(stage)
    questions = [data.queries[int(j)] for j in d["item"]]
    docs = data.docs
    del data
    values = features(d, q, aux, questions, docs, tokens)
    n = len(questions)
    check(n == 2048)
    for i in np.linspace(0, n - 1, 31, dtype=int):
        dd, qq, zz = subsets(d, q, aux, [i])
        own = features(dd, qq, zz, [questions[i]], docs, tokens)
        for k, r in own.items():
            dim = 0 if k in ("chosen", "ids") else 1
            check(np.allclose(r, np.take(values[k], [i], axis=dim), atol=1e-14, rtol=0.0))
    HOME.mkdir(exist_ok=True, parents=True)
    file = path(stage, "input")
    check(action == "export" or file.exists())
    sha = save(file, values)
    report = []
    for j, key in enumerate(mango.MODES):
        report.append(
            dict(
                stage=stage,
                mode=key,
                n=n,
                scores=values["scores"].shape[-1],
                language=values["language"].shape[-1],
                empty=int((values["valid"][j] == 0).sum()),
                isolation=31,
                addresses=tag(values["ids"], values["location"][j]),
                features=tag(values["scores"][j], values["language"][j]),
                sha=sha,
            )
        )
    name = f"pansy_{stage}_input"
    if action == "export":
        write(name, report)
    check(table(name) == [{k: str(v) for k, v in row.items()} for row in report])
    print("verified", stage, action, len(report), sha, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
