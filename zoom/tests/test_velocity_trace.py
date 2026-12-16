import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm.models.qwen3")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


@pytest.mark.parametrize("quantized", [True, False])
@pytest.mark.parametrize("suffix", [1, 6, 11, 45])
@pytest.mark.parametrize("mode", ["ordinary", "encoded", "short"])
def test_trace(quantized, suffix, mode):
    import mlx.nn as nn

    from experiments.folio_validate import synthetic
    from src.folio_cache import Bank
    from src.folio_reader import letter_logits, prefill, tokens
    from src.velocity_trace import arrays, check, inspect, trajectory

    rng = np.random.default_rng(suffix)
    mx.random.seed(1239)
    net = synthetic(64)
    if quantized:
        nn.quantize(net, group_size=64, bits=4)
    prefix = rng.integers(256, size=70).tolist()
    ids = rng.integers(256, size=suffix).tolist()
    banks = prefill(net, prefix, 17)
    if mode == "encoded":
        banks = [b.quantize() for b in banks]
    if mode == "short":
        banks = [Bank(b.offset, b.key[:, :20], b.value[:, :20]) for b in banks]
    seq = trajectory(net, banks, ids)
    y = arrays([seq])
    gap, changes = check(net, banks, ids, seq.final)
    assert gap <= 5e-5 and changes == 0
    drift, n = inspect(y, 1, 3, 128)
    assert drift <= 5e-5 and n == 0
    h = net.model.embed_tokens(tokens(ids))
    for j, (layer, bank) in enumerate(zip(net.layers, banks, strict=True)):
        h = layer(h, bank.mask(len(ids), 4), bank)
        z = letter_logits(net, net.model.norm(h))
        target = np.asarray(h[0, -1])
        x = target / np.sqrt(np.mean(target**2) + net.args.rms_norm_eps)
        np.testing.assert_allclose(np.asarray(z), seq.small[j], atol=5e-5)
        np.testing.assert_allclose(x, seq.state[j], rtol=6e-4, atol=5e-6)
    with pytest.raises(ValueError):
        trajectory(net, banks[:-1], ids)
    with pytest.raises(ArithmeticError):
        inspect(y, 1, 4, 128)
    with pytest.raises(ValueError):
        arrays([])


@pytest.mark.parametrize("short", [True, False])
def test_training_only(tmp_path, short):
    from experiments.folio_validate import synthetic
    from experiments.velocity_train import acquire
    from src.folio_handles import Book
    from src.velocity_store import paths, read

    class Article:
        article = 0
        split = "train"

        def open(self):
            return Book(list(range(100)) * 4, list(range(80)) * 5)

        def requests(self):
            return {"free": list(range(8)), "tails": [[10, 12, 15], [17] * 50, [11, 12]]}

    ref = Article()
    net = synthetic(64)
    row = acquire(net, ref, short=short, location=tmp_path)
    assert row["n"] == (2 if short else 3)
    assert row["prefix"] == (384 if short else 400)
    assert row["ask"] == (51 if short else 55)
    info, table = read(ref, short, tmp_path)
    assert row == info
    assert row["drift"] < 1e-4 and row["error"] < 1e-4
    assert table["state"].shape[1:] == (3, 128)
    assert acquire(net, ref, short=short, location=tmp_path) == row
    with pytest.raises(ArithmeticError):
        acquire(net, ref, short=short, location=tmp_path, chunk=32)
    raw, _ = paths(ref, short, tmp_path)
    raw.write_bytes(raw.read_bytes()[:-1])
    with pytest.raises(ArithmeticError):
        read(ref, short, tmp_path)
    ref.split = "dev"
    with pytest.raises(ValueError):
        paths(ref, short, tmp_path)
