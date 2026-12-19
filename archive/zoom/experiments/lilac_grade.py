"""Read the reference after all split predictions are locked. Publish anonymous counts."""

import sys

import numpy as np

from src.freesia_book import validate
from src.lilac import SPLITS, check, visible
from src.lilac_grade import evaluate, predictions, report
from src.velocity_store import check_seals

from .common import write
from .lilac_inputs import dataset
from .rooted_data import tab


def compute(part, t):
    from .lilac_read import restore

    rows, logp, answers = restore(part)
    lengths, _ = validate(answers)
    generated = [
        t.decode(v[:n].tolist(), skip_special_tokens=True)
        for v, n in zip(answers, lengths, strict=True)
    ]
    estimates = predictions(part, logp, generated, rows)
    raw = dataset(part)
    check(rows == list(map(visible, raw)))
    return evaluate(raw, part, estimates)


def main(mode):
    check(mode in ("export", "verify", "replay"))
    check_seals(
        "LILAC-PLAN",
        "LILAC-INPUTS",
        "LILAC-GRADE-CODE",
        *["LILAC-" + v.upper() + "-BASE" for v in SPLITS],
    )
    if mode == "replay":
        groups = tab("lilac_groups")
    else:
        from .magnolia_inputs import tokenizer

        t = tokenizer()
        groups = [v for part in SPLITS for v in compute(part, t)]
    table = []
    paired = []
    for part in SPLITS:
        stats, tests = report([r for r in groups if r["part"] == part], part)
        (old,) = [t for t in tab("lilac_inputs") if t["part"] == part]
        for k, key in (
            ("n", "n"),
            ("groups", "groups"),
            ("clusters", "passages"),
            ("complete", "size4"),
            ("paraphrase_n", "pair1"),
            ("scope_n", "pair2"),
            ("affirmative_n", "pair3"),
        ):
            check(all(r[k] == int(old[key]) for r in stats))
        table.extend(stats)
        paired.extend(tests)
        print(part, len(stats), len(tests), flush=True)
    for key, rows in (("groups", groups), ("summary", table), ("paired", paired)):
        label = "lilac_" + key
        if mode == "export":
            write(label, rows)
        for left, right in zip(tab(label), rows, strict=True):
            check(left.keys() == right.keys())
            for k, v in right.items():
                check(
                    str(v) == left[k]
                    or (
                        isinstance(v, (float, np.floating))
                        and np.isclose(float(left[k]), v, rtol=1e-10, atol=1e-10)
                    )
                )
    print("verified", mode, len(groups), len(table), len(paired))


if __name__ == "__main__":
    main(sys.argv[1])
