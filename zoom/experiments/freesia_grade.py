"""Lock both answer sets first. Reconstruct prompts and quotations, then compare replies."""

import sys

import numpy as np

from src.data import RESULTS, key
from src.freesia import displays, prepare
from src.freesia_book import PRIMARY, schedule, verify
from src.freesia_grade import CHANGES, FIELDS, METRICS, PATH, inspect
from src.guten import check
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .azalea_inputs import HOME
from .camellia_check import answer_data
from .freesia_read import records, restore
from .guten_data import catalog, inputs
from .guten_enroll import targets
from .guten_marks import labels
from .magnolia_inputs import STORE, tokenizer
from .rooted_data import tab

OUT = RESULTS / "freesia_books.npz"


def scores(seq):
    results = []
    policies = []
    for study, root in (("azalea", HOME), ("magnolia", STORE)):
        f = root / "test-scores.npz"
        (summary,) = tab(study + "_test_record")
        check(digest(f) == summary["sha"])
        with np.load(f) as z:
            check(np.array_equal(z["books"], [int(m["book"]) for m in seq]))
            policies.extend(study + "." + k for k in z["names"])
            results.append(z["hits"])
    return (*policies, "displaced", "blank"), np.concatenate(results, axis=2)


def main(action):
    check(action in ("export", "verify"))
    check_seals(
        "FREESIA-PLAN",
        "FREESIA-RECORD",
        "FREESIA-GRADE-PLAN",
        "FREESIA-READ-CODE",
        "FREESIA-LEGACY",
        "FREESIA-COMBINED",
        "FREESIA-GRADE-CODE",
        "MAGNOLIA-GRADED",
        "AZALEA-GRADED",
        "MAGNOLIA-TEST-DISPLAYS",
        "AZALEA-TEST-DISPLAYS",
        "AZALEA-DISPLAY-CODE",
        "MAGNOLIA-DISPLAY-CODE",
        "GUTEN-MATCH",
        "GUTEN-DATA",
        "CAMELLIA-CODE",
    )
    seq = catalog("test")
    expected, hits = scores(seq)
    check(len(expected) == 226 and hits.shape == (60, 30, 224, 3))
    truth = answer_data(seq)
    gold = labels("test")
    t = tokenizer()
    observed = []
    checks = []
    for j, (m, old, new) in enumerate(
        zip(seq, tab("freesia_legacy_reads"), tab("freesia_combined_reads"), strict=True)
    ):
        check(old["phase"] == "legacy" and new["phase"] == "combined")
        b = inputs(m)
        shelf, marks, task = targets(m, gold)
        ref = sorted(truth[int(m["book"])])
        check([q for q, v in ref] == [key(s) for s in b.questions])
        prev = None
        for phase, r in (("legacy", old), ("combined", new)):
            groups, primary = records(m, phase, j)
            state = restore(m, r)
            p = prepare(shelf, b.questions, groups, primary, t)
            check(p.key() == r["inputs"])
            verify(p, state)
            novel, table, sig = schedule(p, prev)
            prior = table[:, 0] >= 0
            check(len(novel) == int(r["computed"]) and int(prior.sum()) == int(r["earlier"]))
            check(np.array_equal(state["answers"][prior], table[prior]))
            check(np.array_equal(state["signature"], sig))
            check(len(state["answers"]) == int(r["distinct"]))
            check(np.sum(state["inlen"][novel]) == int(r["tokens"]))
            check(np.sum(state["outlen"][novel]) == int(r["answers"]))
            check(np.sum(state["capped"][novel]) == int(r["capped"]))
            idx = state["lookup"]
            check(idx.size == int(r["logical"]))
            check(np.sum(state["inlen"][idx]) == int(r["logical_tokens"]))
            check(np.sum(state["outlen"][idx]) == int(r["logical_answers"]))
            if phase == "legacy":
                prev = state
        check(primary == PRIMARY and p.names == expected)
        names, runs = displays(groups, primary)
        decoded = [
            t.decode(row[:n].tolist(), skip_special_tokens=True)
            for row, n in zip(state["answers"], state["outlen"], strict=True)
        ]
        observed.append(
            inspect(
                shelf,
                marks,
                task.spans,
                b.questions,
                [a for q, a in ref],
                state,
                names,
                runs,
                decoded,
                hits[j],
            )
        )
        checks.append(
            (
                int(m["book"]),
                len(prev["answers"]),
                int(prior.sum()),
                len(novel),
                len(decoded),
                len(prev["answers"]) - int(prior.sum()),
            )
        )
        print(j + 1, m["book"], len(decoded), len(novel), flush=True)
    pack = dict(
        books=np.array([int(m["book"]) for m in seq]),
        names=np.array(expected),
        metrics=np.array(METRICS),
        changes=np.array(CHANGES),
        path_fields=np.array(PATH),
        charges=np.asarray(checks, "i"),
    )
    for j, name in enumerate(FIELDS):
        pack[name] = np.stack([v[j] for v in observed])
    if action == "export":
        np.savez_compressed(OUT, **pack)
    with np.load(OUT) as z:
        check(set(z) == set(pack))
        for k, v in pack.items():
            check(np.array_equal(z[k], v))
    print("verified", action, pack["views"].shape, pack["charges"].sum(0))


if __name__ == "__main__":
    main(sys.argv[1])
