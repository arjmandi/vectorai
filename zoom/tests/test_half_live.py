from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

import torch

from src.absence import Request
from src.absence_decision import PEAK
from src.data import CACHE
from src.fact_codec import encode
from src.half_live import Quote


class Fixed:
    def __call__(self, ids, shape):
        idx = torch.arange(ids.size(1), dtype=torch.float)
        # Every selected answer ends and starts at the last visible wordpiece.
        return (idx + 1)[None, :, None].expand(*shape.shape, 2).contiguous()


@pytest.mark.skipif(not (CACHE / "msmarco" / "tokenizer.json").exists(), reason="tokenizer")
@pytest.mark.parametrize("cut", [0.0, 1e5])
def test_fresh_mixed_lengths(cut):
    q = [
        Request("S", text, "What time")
        for text in ("a blue clock", "the green pen", "the", "", "two o'clock now", "yes")
    ]
    rows = [encode(v.question, (v.sentence,)) for v in q]
    run = Quote(Fixed(), SimpleNamespace(key=PEAK, cut=cut, many=False), capacity=22)
    answers, stages, bill = run(q)
    for (a, spans), item, row in zip(answers, q, rows, strict=True):
        seq = np.flatnonzero(row.shape >= 3)
        if not len(seq) or cut:
            assert (a, spans) == ("", ())
            continue
        j = seq[-1]
        assert a == item.sentence[row.left[j] : row.right[j]]
        assert spans == ((row.left[j], row.right[j]),)
    assert (stages == 6).all()
    assert bill["useful"] * 2 == bill["available"] == sum(len(r.ids) * 12 for r in rows)
    assert bill["calls"] > 1 and bill["padded"] >= bill["useful"]


def test_identical_timings():
    from experiments.absence_times import timings

    names = ("many", "taught_many", "plain_ends", "cap_flow_reserve_500")
    pairs = {(k, t) for k in range(2) for t in names}
    q = {p: dict(em=0.6, f1=0.68 if p[1] != "plain_ends" else 0.62) for p in pairs}
    t = {p: [dict(n=512, load_s=1, serve_s=7 - 2 * names.index(p[1]))] for p in pairs}
    diffs = {p: int(p[1] != "many") for p in pairs}
    out = timings(t, q, "many", names, diffs, draws=25)
    assert all(v["cheapest"] == "taught_many" for v in out)
    assert all(v["identical"] == "many" for v in out)
    assert out[-1]["reference"] == pytest.approx(4.0)
    assert out[-1]["fast"] == pytest.approx(3.0)
