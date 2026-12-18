import numpy as np
import pytest

from src.bluebell_device import Tree, batch


def test_repeated_paths_on_same_label_and_no_sibling_leak():
    q = Tree.make(((7, 8, 1), (3, 1), (7, 8, 3, 1)))
    assert q.states == ((), (7,), (7, 8), (3,), (7, 8, 3))
    assert q.sources == ((0, 1, 2), (0, 3), (0, 1, 2, 4))
    assert q.attention[-1].tolist() == [True, True, True, False, True]
    with pytest.raises(ValueError):
        Tree.make(((2, 1), (2, 1)))


def test_reproduces_ordinary_forced_answers_and_bias_at_real_depths():
    torch = pytest.importorskip("torch", exc_type=ModuleNotFoundError)
    tx = pytest.importorskip("transformers", exc_type=ModuleNotFoundError)
    from src.hyacinth_device import naive

    with torch.random.fork_rng():
        torch.manual_seed(384)
        cfg = tx.T5Config(
            vocab_size=51,
            d_model=512,
            d_kv=64,
            d_ff=64,
            num_layers=2,
            num_decoder_layers=2,
            num_heads=6,
            feed_forward_proj="gated-gelu",
            tie_word_embeddings=False,
            decoder_start_token_id=0,
            pad_token_id=0,
            eos_token_id=1,
        )
        net = tx.T5ForConditionalGeneration(cfg).eval().requires_grad_(False)
        targets = ((12, 1), (5, 1), (18, 7, 6, 1), (18, 7, 13, 1))
        rows = ((27, 26, 3, 1), (35, 46, 16, 11, 45, 1))
        result, info = batch(net, rows, Tree.make(targets), (12, 5, 18), True)
        original = np.stack([naive(net, v, targets) for v in rows])
        assert info["gap"] < 0.0001 and np.max(np.abs(original - result["logp"])) < 0.0002
        a = result["exact"]
        b = result["channels"][:, :, 4]
        assert a.shape == (2, 2, 3) and np.max(np.abs(a - b)) < 0.012
        small, _ = batch(net, rows, Tree.make(targets[:2]), (12, 5, 18))
        assert np.allclose(small["logp"], result["logp"][:, :2], atol=0.0002)
