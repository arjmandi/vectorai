import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def model_and_data(method="full", n=17):
    pytest.importorskip("mlx_lm.models.qwen3")
    from experiments.folio_validate import synthetic
    from src.folio_cache import Bank
    from src.spine_state import record

    rng = np.random.default_rng(411)
    mx.random.seed(983211)
    model = synthetic(64)
    prefix = rng.integers(0, 256, 57).tolist()
    tail = rng.integers(0, 256, n).tolist()
    mem, state = record(model, prefix, 24, 17)
    if method == "bias":
        # Explicit masses are attached only to interior positions.
        banks = []
        for bank in mem:
            k, v = bank.interior()
            b = mx.array(rng.normal(size=k.shape[:2]), dtype=mx.float32)
            banks.append(bank.replace(k, v, b))
        mem = banks
    elif method == "int4":
        mem = [b.quantize() for b in mem]
    elif method == "short":
        mem = [Bank(b.offset, b.key[:, :13], b.value[:, :13]) for b in mem]
    return model, mem, state, tail, prefix


@pytest.mark.parametrize("bank", ["full", "bias", "short", "int4"])
@pytest.mark.parametrize("tail", [1, 2, 11])
def test_exact_last(bank, tail):
    from src.folio_reader import read as all_tokens
    from src.spine_read import Exit, read
    from src.spine_state import fit

    net, mem, state, ids, prefix = model_and_data(bank, tail)
    ref = np.asarray(all_tokens(net, mem, ids))
    cases = [
        (3, "early", 1),
        (2, "copy", 1),
        (1, "copy", tail),
        (1, "omit", tail),
        (2, "state", 2),
        (1, "two", tail),
        (1, "slope", tail),
    ]
    for s, mode, a in cases:
        route = Exit(s, mode, a)
        p = fit(state, s, 1, mode) if route.learned else None
        y = read(net, mem, ids, route, p)
        np.testing.assert_allclose(np.asarray(y), ref, atol=2e-5)


@pytest.mark.parametrize("renumber", [True, False])
def test_two_positions(renumber):
    from src.folio_reader import letter_logits, tokens
    from src.spine_read import Exit, read

    net, banks, states, ids, prefix = model_and_data()
    # Full dense forward for the first block. Above it, only the first and final positions see updates.
    h = net.model.embed_tokens(tokens(prefix + ids))
    h = net.layers[0](h, "causal", None)
    t = h.shape[1]
    if renumber:
        h = mx.concatenate([h[:, :1], h[:, -1:]], axis=1)
        mask = "causal"
    else:
        pos = mx.arange(t)
        mask = (pos[:, None] >= pos[None, :]) & ((pos == 0) | (pos == t - 1))[None, :]
    for layer in net.layers[1:]:
        h = layer(h, mask, None)
    expected = letter_logits(net, net.model.norm(h))
    estimate = read(net, banks, ids, Exit(1, "two_first" if renumber else "two_far"))
    np.testing.assert_allclose(np.asarray(estimate), np.asarray(expected), atol=4e-5)


@pytest.mark.parametrize("mode", ["copy", "state", "two", "slope"])
@pytest.mark.parametrize("bank", ["full", "bias"])
def test_match_dense_frozen(mode, bank):
    from src.folio_reader import letter_logits, tokens
    from src.spine_read import Exit, read
    from src.spine_state import fit

    net, banks, states, ids, _ = model_and_data(bank)
    route = Exit(1, mode, 4)
    path = fit(states, route.stop, 1, mode) if route.learned else None
    h = net.model.embed_tokens(tokens(ids))
    prior = h
    h = net.layers[0](h, banks[0].mask(len(ids), 4), banks[0])
    fixed = h[:, :-4]
    active = h[:, -4:]
    for i in [1, 2]:
        inputs = fixed
        # Apply the real layer to the entire sequence. For a fitted path intercept its normalization
        # and replace only the rows for the frozen tokens by their prediction.
        layer = net.layers[i]
        whole = mx.concatenate([inputs, active], axis=1)
        norm = layer.input_layernorm(whole)
        if path is not None and i > 1:
            z = path.predict(i, path.inputs(fixed, prior[:, :-4]))
            norm = mx.concatenate([z * layer.input_layernorm.weight, norm[:, -4:]], axis=1)
        y = whole + layer.self_attn(norm, banks[i].mask(len(ids), 4), banks[i])
        y = y + layer.mlp(layer.post_attention_layernorm(y))
        active = y[:, -4:]
    target = letter_logits(net, net.model.norm(active))
    result = read(net, banks, ids, route, path)
    np.testing.assert_allclose(np.asarray(result), np.asarray(target), atol=4e-5)


def test_asymmetric_and_corrections():
    from src.folio_reader import letter_logits, tokens
    from src.orbit_fit import project
    from src.spine_read import Exit, block, read
    from src.spine_state import probes

    net, banks, states, ids, _ = model_and_data("bias")
    compact = []
    updates = []
    for layer, b, seq in zip(net.layers, banks, states, strict=True):
        q = probes(layer, seq).reshape(b.key.shape[0], -1, b.key.shape[-1])
        new, adj, _ = project(q, b, None, "paired", 0.5)
        compact.append(new)
        updates.append(adj)
    h = net.model.embed_tokens(tokens(ids))
    for layer, bank, adj in zip(net.layers, compact, updates, strict=True):
        h = block(layer, h, bank, adjust=adj)
    target = letter_logits(net, net.model.norm(h))
    estimate = read(net, compact, ids, Exit(2, "copy"), updates=updates)
    np.testing.assert_allclose(np.asarray(target), np.asarray(estimate), atol=5e-5)
    with pytest.raises(ValueError):
        read(net, compact, ids, Exit(2, "two_first"), updates=updates)
    with pytest.raises(ValueError):
        read(net, compact, ids, Exit(2, "state"))
    with pytest.raises(ValueError):
        Exit(0, "state")
