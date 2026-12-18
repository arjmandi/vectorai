"""Score nested edits once all reader outputs for a split have been frozen."""

import sys

import numpy as np

from src.clover_grade import aggregate, summaries, verify
from src.data import RESULTS
from src.guten import check
from src.jonquil import IDS, PARTS, Inputs
from src.jonquil_grade import CONFIGS, POLICIES, audit, compare, crossing, summarize
from src.lavender import ADAPTERS
from src.lavender_fit import policy
from src.lavender_grade import changes
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def earlier():
    from .lavender_grade import earlier as panels

    check_seals(
        "LAVENDER-GRADED", "LAVENDER-TEST-VOTES", "LAVENDER-GRADE-CODE", "LAVENDER-FIT-CORE"
    )
    tags = [q["tag"] for q in table("lavender_test_fit")]
    readers = [policy(t, k) for k in (False, True) for t in tags]
    with np.load(RESULTS / "lavender_passages.npz") as f:
        d = dict(f)
    verify(d)
    prior = panels()
    check(len(readers) == 360 and sum(len(r) for r, _ in prior) == 462)
    return [*prior, (readers, d)]


def emit(k, rows, action):
    if action == "export":
        write(k, rows)
    check(table(k) == [{u: str(v) for u, v in row.items()} for row in rows])
    print("verified", action, k, len(rows), flush=True)


def validate_report(part, report, x, prior):
    verify(report)
    with np.load(RESULTS / f"catnip_{part}_passages.npz") as z:
        before = z["counts"][:, IDS]
    audit(x, before, report)
    if part == "test":
        ps, d = prior[0]
        for mode in ADAPTERS:
            j = CONFIGS.index(("earlier", mode))
            k = next(i for i, s in enumerate(ps) if s.name == mode)
            for column, axis in (("values", 2), ("all_three", 1), ("moves", 1)):
                check(
                    np.array_equal(
                        np.take(d[column], k, axis=axis), np.take(report[column], j, axis=axis)
                    )
                )


def run(part, action):
    check(part in PARTS and action in ("export", "verify", "replay"))
    uid = part.upper()
    check_seals(
        "JONQUIL-PLAN",
        "JONQUIL-READ-PLAN",
        "JONQUIL-GRADE-PLAN",
        "JONQUIL-CORE",
        "JONQUIL-INPUT-CODE",
        "JONQUIL-READ-CODE",
        "JONQUIL-GRADE-CORE",
        "JONQUIL-GRADE-CODE",
        "CATNIP-" + uid + "-GRADED",
        "CATNIP-GRADE",
        "CATNIP-SCREENS",
        "LAVENDER-GRADE-CORE",
        "CLOVER-GRADE-CORE",
        "MYRTLE-GRADED",
    )
    if action != "export":
        check_seals("JONQUIL-" + uid + "-GRADED")
    prior = earlier() if part == "test" else []
    name = "jonquil_" + part + "_"
    path = RESULTS / (name + "passages.npz")
    if action != "replay":
        from .catnip_views import restore
        from .jonquil_read import read
        from .lilac_inputs import dataset, requests

        p = Inputs.load(part)
        logits = np.stack([read(part, m, p) for m in ADAPTERS], axis=-2)
        n = len(logits)
        # Request, policy, width, adapter, class to request, width, ordered policy.
        vote = logits.argmax(-1).transpose(0, 2, 1, 3).reshape(n, 4, len(CONFIGS)).astype("u1")
        data = dataset(part)
        report = aggregate(data, vote)
        verify(report)
        x = crossing(data, requests(part), restore(part)[:, IDS], vote)
        validate_report(part, report, x, prior)
        dec = {s.name: i for i, s in enumerate(POLICIES)}
        emit(name + "changes", changes(data, vote, dec), action)
        check(action == "export" or path.exists())
        save(path, dict(**report, cross=x))
    with np.load(path) as f:
        d = dict(f)
    x = d.pop("cross")
    validate_report(part, d, x, prior)
    emit(name + "cross", summarize(part, x), action)
    emit(name + "summary", summaries(POLICIES, d, part), action)
    emit(name + "paired", compare([(POLICIES, d), *prior]), action)


if __name__ == "__main__":
    run(*sys.argv[1:])
