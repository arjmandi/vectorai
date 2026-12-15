from math import exp, log
from pathlib import Path
from random import Random

import pytest

from src.atlas import Atlas
from src.catalog import Catalog, unpack
from src.pocket import merged, pack_small, quantize, recover, restore, unpack_small

ROOT = Path(__file__).resolve().parents[1] / "output"


@pytest.mark.parametrize("bits", range(1, 17))
@pytest.mark.parametrize("n", (1, 2, 7, 17, 125))
def test_round_trip(bits, n):
    r = Random(bits * n + 11)
    scale = [exp(r.uniform(-4, 2)) for _ in range(n)]
    lo, step, data = quantize(scale, bits)
    assert len(data) == (bits * n + 7) // 8
    decoded = recover(data, n, bits, lo, step)
    assert all(abs(log(x / y)) <= 0.5 * step + 1.0e-12 for x, y in zip(scale, decoded, strict=True))
    with pytest.raises(ValueError):
        recover(data[:-1], n, bits, lo, step)
    for _ in range(10):
        score = [r.random() * v for v in scale]
        actual = max(range(n), key=lambda j: score[j])
        forecast = [x * y / z for x, y, z in zip(score, decoded, scale, strict=True)]
        order = sorted(range(n), key=lambda j: -forecast[j])
        if n > 1 and forecast[order[0]] > forecast[order[1]] * exp(step + 1.0e-10):
            assert actual == order[0]


@pytest.mark.parametrize("length", (1, 20, 200, 10001))
def test_equivalence(length):
    vocab = [f"term{i}" for i in range(length)]
    rows = [(str(k), k == 0, vocab[k::3], []) for k in range(min(3, length))]
    packed = merged(rows)
    aliases, stop = restore(packed, vocab)
    assert len(aliases) == length
    for i, w in enumerate(vocab):
        assert aliases[w] == min(vocab[i % 3 :: 3])
        assert (aliases[w] in stop) == (i % 3 == 0)
    with pytest.raises(ValueError):
        restore(packed + b"_", vocab)


@pytest.mark.parametrize("offline", [True, False])
def test_alice(offline):
    book = Atlas.unpack((ROOT / "alice-planned.vza").read_bytes())
    state = unpack((ROOT / "alice.vix").read_bytes())
    body = pack_small(book, state, offline=offline)
    saved = (ROOT / ("alice.vxl" if offline else "alice.vxs")).read_bytes()
    # The zlib build may differ between platforms.
    assert unpack_small(book, body) == unpack_small(book, saved)
    reader = Catalog.decode(book, body)
    ref = Catalog(book, state)
    assert all(0.0 < v for v in reader.scale)
    for k in (
        "wine tea",
        "the playing cards",
        "croquet",
        "Cheshire cat",
        "rabbit",
        "garden",
        "Queen hearts",
    ):
        for stem in [True, False]:
            a = reader.search(k, stem)
            b = ref.search(k, stem)
            if a and a[0]["scale_certified"]:
                assert a[0]["chapter"] == b[0]["chapter"]
                assert (
                    ref.plan(k, stem_all=stem).open(64)["text"]
                    == reader.plan(k, stem_all=stem).open(64)["text"]
                )
    for s in (body + b"_", body[:12], body[:-4]):
        with pytest.raises(ValueError):
            Catalog.decode(book, s)
