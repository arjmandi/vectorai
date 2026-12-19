import numpy as np

from experiments.punct import Pages, same, scan, sign
from experiments.punct_report import reference
from src.guten import Shelf
from src.guten_clauses import Library
from src.punct import Packed


def test_independent_rebuild():
    rng = np.random.default_rng(108)
    for n in [1, 2, 63, 64, 65, 191, 255, 256, 257, 600, 1234]:
        text = [
            " ".join(rng.choice(["hey!", "word", "—", "yes?”", "stop", "hmm…", "oh,"], n)),
            "hi!",
            "ice " * n,
        ]
        s = Shelf.build(text)
        rows = Pages.make(np.diff(s.ptr))
        bits = Packed.build(s).bits
        a = scan(s, Library.build(s))
        b = scan(rows, reference(rows, bits))
        same(a, b)
        assert sign(a) == sign(b)
