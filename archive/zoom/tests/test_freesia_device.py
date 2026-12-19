import pytest


def test_ordered_groups():
    pytest.importorskip("torch", exc_type=ModuleNotFoundError)
    from src.freesia_device import store

    groups = list(store([range(i) for i in [3, 6, 6, 12, 30]], slots=16))
    assert groups == [[0, 1], [2], [3], [4]]
    with pytest.raises(ValueError):
        list(store([range(3), range(1)]))


def test_checked_greedy_paths():
    torch = pytest.importorskip("torch", exc_type=ModuleNotFoundError)
    tx = pytest.importorskip("transformers", exc_type=ModuleNotFoundError)
    from src.freesia_device import generate

    with torch.random.fork_rng():
        torch.manual_seed(1334)
        cfg = tx.T5Config(
            vocab_size=51,
            d_model=512,
            d_kv=64,
            d_ff=64,
            num_layers=8,
            num_decoder_layers=8,
            num_heads=6,
            feed_forward_proj="gated-gelu",
            tie_word_embeddings=False,
            decoder_start_token_id=0,
            pad_token_id=0,
            eos_token_id=1,
        )
        net = tx.T5ForConditionalGeneration(cfg).eval().requires_grad_(False)
        rows = [(10, 11, 13, 16, 1), (4, 1), (5, 29, 30, 1)]
        out, bill = generate(net, rows, max_new=4)
        assert bill["scheduled"] >= bill["used"] and bill["used"] == sum(map(len, out))
        for r, v in zip(rows, out, strict=True):
            pred = net.generate(
                input_ids=torch.tensor([r]), max_new_tokens=4, num_beams=1, do_sample=False
            )
            assert v == tuple(pred.tolist()[0][1:])
