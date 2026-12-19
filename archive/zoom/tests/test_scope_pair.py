from collections import Counter

import numpy as np

from src.scope_pair import ROLES, SEED, assemble


def test_editions_no_labels():
    d = [(11, 1, 0), (11, 1, 1), (11, 1, 2), (11, 2, 2), (11, 2, 0), (13, 1, 0), (19, 1, 2)]
    rows = [
        dict(
            PassageID=p,
            QuestionID=q,
            PassageEditID=e,
            sentence1=f"text {p} {e}",
            sentence2=f"request {q}",
        )
        for p, q, e in d
    ]
    sheets, owner, pair, summary = assemble(rows)
    assert Counter(sheets["a"] + sheets["b"]) == Counter(
        ["text 11 0", "text 11 2", "text 13 0", "text 13 0", "text 19 2", "text 19 2"]
    )
    direction = np.random.default_rng(SEED).integers(0, 2, size=3)[0]
    assert sheets["ab"[direction]][0] == "text 11 0"
    assert owner.tolist() == [0, 0]
    assert summary["paired"] == summary["excluded"] == summary["missing"] == 2
    assert sheets["queries"][0::4] == ["request 1", "request 2"]
    for i, k in enumerate(ROLES[1:]):
        assert sheets["queries"][i + 1] == "request 1 Answer: " + k + "."
    for j, (a, b) in enumerate(pair):
        assert rows[a]["sentence1"] == sheets["a"][owner[j]]
        assert rows[b]["sentence1"] == sheets["b"][owner[j]]
    over, _, p2, _ = assemble([{**v, "label": "secret"} for v in rows])
    assert over == sheets and np.array_equal(pair, p2)
