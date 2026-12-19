import numpy as np
import pytest

from src.compass import Packet, Reader
from src.compass_fit import Target, full, learn
from src.compass_study import Candidate, fit


def test_candidates_no_knowledge_of_panel():
    rng = np.random.default_rng(41371)
    w = rng.normal(size=(28, 24))
    raw = rng.normal(size=(317, 24))
    ids = rng.integers(len(w), size=len(raw), dtype=np.uint16)
    share = learn(w, [(ids[:209], raw[:209]), (ids[209:], raw[209:])])[0]
    doc, n = raw[100:], len(raw) - 100
    tokens = ids[100:]
    ptr = np.unique(np.r_[0, np.arange(7, n, 12), n])
    q = raw[:90]
    seen = []
    run = fit(share, q, doc, tokens, ptr, train=48, tick=seen.append)
    assert seen == ["source", "reference", "words", "fit"]
    assert len(run.rows) == len({r["candidate"] for r in run.rows}) == 71
    assert len(run.chosen) == 13
    ref = Target(full(doc, ptr, q[48:]))
    for tag, (key, row, data) in run.chosen.items():
        assert key[1] == row["candidate"]
        assert row["bytes"] == len(data)
        record = Packet.read(data, share)
        assert record.coef.shape == (len(ptr) - 1, row["width"])
        panel = Reader(share, record).score(q[48:], ids[48:90], np.arange(43))
        actual = ref.compare(panel).summary()
        for value in ("error", "overlap", "selection"):
            np.testing.assert_allclose(actual[value], row[value], atol=2e-13)
        eligible = []
        for r in run.rows:
            sel = Candidate(r["mode"], r["setting"], r["bits"], r["penalty"], None)
            if tag in sel.eligible():
                eligible.append((r["selection"], r["candidate"]))
        assert key == min(eligible)
    with pytest.raises(ValueError):
        fit(share, q[:2], doc, tokens, ptr, train=2)
