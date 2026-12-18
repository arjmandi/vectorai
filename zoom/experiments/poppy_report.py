"""Public numerical replay. Never read a hidden question, answer or passage."""

import sys

import numpy as np

from src.guten import check
from src.poppy_decision import choose
from src.poppy_evaluation import unpack
from src.poppy_report import paired, summarize
from src.poppy_store import read
from src.tulip import ROOT
from src.velocity_store import check_seals

from .common import write


def results(split):
    with np.load(ROOT / "results" / ("poppy_" + split + "_books.npz")) as z:
        d = dict(z)
    return d["books"], *unpack(d)


def main(action):
    check(action in ("export", "replay"))
    check_seals(
        "POPPY-FIT-PLAN",
        "POPPY-FIELD-PLAN",
        "POPPY-SELECTED",
        "POPPY-GRADED",
        "POPPY-REPORT-CODE",
        "POPPY-GRADE-CODE",
        "POPPY-DECISION-CODE",
        "POPPY-VALUE-CODE",
        "POPPY-STORE-CODE",
        "POPPY-LEARN-CODE",
        "AZALEA-REPORT-CODE",
    )
    ids, config, a, b = results("val")
    books, again, x, y = results("test")
    check(
        len(ids) == 16 and len(books) == 60 and not set(ids).intersection(books) and again == config
    )
    choice = choose(config, a[..., :2].sum(0) * (100.0 / 480))
    check(read("choice") == [{k: str(v) for k, v in row.items()} for row in choice])
    summary = summarize("val", config, a, b) + summarize("test", config, x, y)
    contrasts = []
    for j, k in enumerate(("f1", "hit", "em")):
        contrasts += paired(config, x[..., j], choice, k)
        print(k, len(contrasts), flush=True)
    for tag, rows in (("summary", summary), ("paired", contrasts)):
        if action == "export":
            write("poppy_" + tag, rows)
        for ref, row in zip(read(tag), rows, strict=True):
            check(row.keys() == ref.keys())
            for key, v in row.items():
                if ref[key] != str(v):
                    check(
                        isinstance(v, (float, np.floating))
                        and np.isclose(float(ref[key]), float(v), rtol=1.0e-10, atol=1.0e-10)
                    )
    print("verified", action, len(books), len(config), len(summary), len(contrasts))


if __name__ == "__main__":
    main(sys.argv[1])
