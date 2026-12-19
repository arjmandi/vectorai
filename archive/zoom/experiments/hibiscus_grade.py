"""Anonymous passage outcomes and complete comparator re-selection."""

import sys

import numpy as np

from src.clover_grade import aggregate, summaries, verify
from src.data import RESULTS
from src.edelweiss_counts import RESPONSE, TALLY, markers
from src.guten import check
from src.hibiscus_fit import FAMILIES
from src.hibiscus_grade import compare, direction, policies
from src.jonquil_grade import POLICIES
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .edelweiss import summarize
from .hibiscus_fit import predictions, selection, target
from .jonquil_grade import earlier
from .lilac_inputs import dataset


def prior():
    check_seals("JONQUIL-TEST-GRADED", "JONQUIL-GRADE-CODE")
    with np.load(RESULTS / "jonquil_test_passages.npz") as f:
        d = dict(f)
    d.pop("cross")
    verify(d)
    return [(POLICIES, d), *earlier()]


def capture(side, picks):
    f = predictions(side, "test")
    raw = dataset("test")
    votes = f["votes"]
    data = aggregate(raw, votes)
    all_scores = f["scores"]
    selected = f["selected"].tolist()
    results = []
    for rec in picks:
        idx = int(rec["index"])
        z = all_scores[:, :, selected.index(idx)]
        check(np.array_equal(z.argmax(-1), votes[:, :, idx]))
        results.append(markers(raw, z))
    data["blocks"], data["edits"] = [np.stack(a, axis=1) for a in zip(*results, strict=True)]
    return data


def check_counts(report, picks, b, x):
    verify(report)
    check(int(report["open"]) == 89)
    check(b.shape == (700, 7, 2, 5, len(TALLY)) and x.shape == (700, 7, 3, 2, 4, len(RESPONSE)))
    for j, r in enumerate(picks):
        i = int(r["index"])
        for h in range(2):
            check(np.array_equal(b[:, j, h, :4, 1], report["values"][:, :, i, 2 + h]))
            check(np.array_equal(b[:, j, h, 4, 1], report["all_three"][:, i, 1 + h]))
        check(
            np.array_equal(
                x[:, j, :, :, :, 1].sum(2).transpose(0, 2, 1), report["values"][:, :, i, 4:]
            )
        )


def diagnostics(b, x):
    with np.load(RESULTS / "edelweiss_test_passages.npz") as f:
        names = f["names"].tolist()
        rivals = ["blend_direct", "blend_joint", "group_joint"]
        ids = [names.index(s) for s in rivals]
        b1, x1 = f["blocks"][:, ids], f["pairs"][:, ids]
    return direction([*FAMILIES, *rivals], np.concatenate([b, b1], 1), np.concatenate([x, x1], 1))


def run(side, act):
    check(side in ("archive", "canonical") and act in ("export", "verify", "replay"))
    check_seals(
        "HIBISCUS-PLAN",
        "HIBISCUS-CORE",
        "HIBISCUS-FIT-CODE",
        "HIBISCUS-GRADE-CODE",
        target(side, "test"),
        "EDELWEISS-COUNT",
        "EDELWEISS-CODE",
        "EDELWEISS-TEST-GRADED",
    )
    if act != "export":
        check_seals("HIBISCUS-" + side.upper() + "-GRADED")
    root = f"hibiscus_{side}_"
    path = RESULTS / (root + "passages.npz")
    picks = selection(side)
    if act != "replay":
        data = capture(side, picks)
        check(act == "export" or path.exists())
        save(path, data)
        print("checked requests", side, act, flush=True)
    with np.load(path) as a:
        d = dict(a)
    b, x = d.pop("blocks"), d.pop("edits")
    check_counts(d, picks, b, x)
    groups, edits = summarize("test", FAMILIES, b, x)
    methods = policies()
    reports = [(methods, d), *prior()]
    out = dict(
        summary=summaries(methods, d, "test"),
        groups=groups,
        edits=edits,
        direction=diagnostics(b, x),
        paired=compare(reports, picks),
    )
    for k, rows in out.items():
        name = root + k
        if act == "export":
            write(name, rows)
        check(table(name) == [{a: str(v) for a, v in r.items()} for r in rows])
        print(side, act, name, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
