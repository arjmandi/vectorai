"""Read the displayed tail-entity scores in a published notebook. Never run its cells."""

import hashlib
import json
import re
import sys
import urllib.request

import numpy as np
import pandas as pd

from src.absence import HOME
from src.data import RESULTS

from .common import write

COMMIT = "251fd8346bf1ce5f3dee3e8139c5a4cc699efa1c"
BLOB = "e1998c983012b76309352d7410844a0c6a526459"
NOTE = HOME / "qa-zre-scores.ipynb"
URL = f"https://raw.githubusercontent.com/fyshelab/QA-ZRE/{COMMIT}/tail-gen-eval.ipynb"
METRIC = ["precision", "recall", "f1", "em", "tnr", "strict"]
CONTROL = ["many", "many_single", "ends", "roberta", "frozen"]


def parse(blob):
    # This is a git blob identifier, used only to identify the public artifact.
    key = hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest()
    if key != BLOB:
        raise ValueError("Check upstream revision")
    payload = json.loads(blob)
    cell = payload["cells"][17]
    s = "".join(cell["source"])
    if not all(t in s for t in ("gold templates", "test.{}", "range(1, 11", "avg_f1/10.0")):
        raise ValueError("Incorrect comparison")
    lines = cell["outputs"][0]["text"]
    data = []
    for row in lines:
        match = re.fullmatch(r"(\d+) \[([\d.]+)\] \[([\d.]+)\] \[([\d.]+)\]", row.strip())
        if match:
            a, b, c, d = match.groups()
            data.append(
                dict(
                    fold=int(a) - 1,
                    paper_f1=float(b) / 100,
                    paper_p=float(c) / 100,
                    paper_r=float(d) / 100,
                )
            )
    if [v["fold"] for v in data] != list(range(10)):
        raise ValueError("Need every fold")
    np.testing.assert_allclose(np.mean([v["paper_f1"] for v in data]), 0.58891, atol=1e-14)
    return data


def comparison(rows):
    panels, prices, checks, audits = [], [], [], []
    for case in rows:
        k = case["fold"]

        def load(tag, k=k):
            return pd.read_csv(RESULTS / f"absence_{k}_{tag}.csv")

        grades = load("grade")
        raw = grades[grades.group == "all"].set_index("method")
        check = load("judge").set_index("method")
        for method in CONTROL:
            g = raw.loc[method]
            assert g.n == 12000 and g.positives == 6000
            assert (
                np.max(
                    abs(
                        check.loc[method, ["precision", "recall", "f1"]].values.astype(float)
                        - g[["precision", "recall", "f1"]].values.astype(float)
                    )
                )
                < 1e-12
            )
            case[method] = g.f1
            case[method + "_diff"] = g.f1 - case["paper_f1"]
        audits.append(dict(fold=k, n=len(check), maximum=check["diff"].max()))
        for model in ["base", "joint"]:
            prices.append(load("test_" + model + "_build"))
        panels.append(grades)
        checks.append(case)
    write("absence_landmark", checks)
    write("absence_audit", audits)
    p = pd.concat(prices)
    p.groupby("kind")[["n", "beyond", "source_empty", "tokens"]].sum().reset_index().to_csv(
        RESULTS / "absence_inputs.csv", index=False
    )
    scores = pd.concat(panels)
    agg = {k: "mean" for k in METRIC}
    agg.update(
        {
            k: "sum"
            for k in [
                "n",
                "positives",
                "negatives",
                "failures",
                "raw_return",
                "correct",
                "spans",
                "silent_on_positive",
            ]
        }
    )
    final = scores.groupby(["method", "group"]).agg(agg).reset_index()
    final.to_csv(RESULTS / "absence_open_macro.csv", index=False)
    m = pd.DataFrame(checks)
    print(m[["fold", "paper_f1", *CONTROL]].round(5).to_string(index=False))
    print("Diff, best, worst, wins")
    for method in CONTROL:
        d = m[method + "_diff"]
        print(method, d.mean(), d.max(), d.min(), (d > 0).sum())


if __name__ == "__main__":
    if sys.argv[1:] == ["fetch"]:
        with urllib.request.urlopen(URL, timeout=60) as f:
            blob = f.read()
        parse(blob)
        NOTE.write_bytes(blob)
    elif sys.argv[1:]:
        raise SystemExit(
            "use fetch to obtain the published fold scores, or no arguments to compare"
        )
    comparison(parse(NOTE.read_bytes()))
