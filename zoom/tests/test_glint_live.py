import numpy as np
import pytest

from src.glide_live import Live
from src.glimpse import prepare
from src.glimpse_live import cut
from src.glimpse_read import STAGES
from src.glint import METHODS, VIEWS, visible
from src.glint_live import Service


@pytest.mark.parametrize("fm", METHODS)
def test_verified(fm):
    from src.corroborate import stem

    b = prepare(
        [
            "rain snow frost the",
            "rain snow water the",
            "rain glass pond the",
            "rain stream the",
            "rain water snow",
        ],
        lambda x: np.full((len(x.keys), 2), [0.25, 0.04]),
    )
    rng = np.random.default_rng(42)
    full = rng.normal(size=(5, 2, 58))
    early = rng.normal(size=(5, 2, STAGES[fm][1])) if fm in STAGES else None
    tests = [
        "rain",
        "a",
        "",
        "a 🪴 中 \t",
        "rain " * 24,
        "water " * 96,
        "snow " * 50 + "the " * 134,
        "the rain snow frost " * 13 + "a\n",
        "a " * 45 + "stream",
        "water " * 100 + "rain " * 190 + "pond",
    ]
    ref = Live(b, "order", full, {})
    for view in VIEWS:
        m = visible(b, view)
        for h in ([-1, 0, 1, 1], [9, 9, 9, 9], [0, 0, 0, 0], [1, 1, 1, 1], [-1, -1, -1, -1]):
            s = Service(b, fm, view, full, early, h)
            reader = Live(b, fm, early, {})
            for text in tests:
                addr, gap, slot, end, small, checks, large = s.serve(text)
                word = text[:end].split()
                assert len(word) == min(
                    (24, 48, 96, 192, len(text.split()))[slot], len(text.split())
                )
                reader.read.begin()
                bill = 0
                a = z = t = 0
                for j, limit in enumerate(h):
                    z = cut(text, j, z)
                    if z == len(text):
                        break
                    if limit < 0:
                        continue
                    words = " ".join(
                        x for x in text[a:z].split() if stem(x) in b.index and m[b.index[stem(x)]]
                    )
                    guess, score = reader.add(words, j)
                    bill = reader.read.charges()[2]
                    t += 1
                    if score >= limit:
                        assert (guess, score, j, z, 0) == (addr, gap, slot, end, large)
                        break
                    a = z
                if slot == 4:
                    assert (addr, gap, slot, end, large, 0) == ref.serve(text, "full")
                assert bill == small and t == checks
