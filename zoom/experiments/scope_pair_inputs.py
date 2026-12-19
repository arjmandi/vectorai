"""Build the two editions without giving the readers labels or evidence addresses."""

import json
import sys

import numpy as np

from src.scope_pair import (
    HOME,
    PASSAGES,
    QUESTIONS,
    assemble,
    check,
    emit,
    lock,
    paths,
    save,
    sha,
)

from .lilac_inputs import dataset


def run(act):
    check(act in ("export", "verify"))
    lock("SCOPE-PAIR-PLAN", "SCOPE-PAIR-INPUT")
    raw = dataset("test")
    visible = [
        {k: t[k] for k in ("sentence1", "sentence2", "PassageID", "QuestionID", "PassageEditID")}
        for t in raw
    ]
    data, owner, pairs, info = assemble(visible)
    check(len(raw) == 7240 and len(data["a"]) == len(data["b"]) == PASSAGES)
    check(pairs.shape == (QUESTIONS, 2) and len(data["queries"]) == 4 * QUESTIONS)
    check(info["missing"] == 14 and info["groups"] == 2057 and owner.shape == (QUESTIONS,))
    check(np.unique(pairs).size == 2 * QUESTIONS and np.all((owner >= 0) & (owner < PASSAGES)))
    for j, (a, b) in enumerate(pairs):
        check(
            visible[a]["sentence1"] == data["a"][owner[j]]
            and visible[b]["sentence1"] == data["b"][owner[j]]
        )
        check(visible[b]["sentence2"] == data["queries"][4 * j] == visible[a]["sentence2"])
    HOME.mkdir(parents=True, exist_ok=True)
    t, u = paths()
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    if act == "export" and not t.exists():
        with t.open("xb") as f:
            f.write(blob)
    check(t.read_bytes() == blob)
    save(u, dict(owner=owner, pairs=pairs), act)
    info.update(
        texts=sha(t),
        private=sha(u),
        **{k + "_words": sum(len(r.split()) for r in a) for k, a in data.items()},
    )
    emit("inputs", [info], act)
    print(act, info)


if __name__ == "__main__":
    run(*sys.argv[1:])
