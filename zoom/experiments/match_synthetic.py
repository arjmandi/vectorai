"""Random small-width 36-block wiring check with the true number of query and KV heads."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from mlx_lm.models.qwen3 import Model, ModelArgs

from experiments.match_trial import smoke
from src.folio_handles import Book
from src.folio_run import table


def main():
    mx.set_default_device(mx.cpu)
    mx.random.seed(398970)
    r = np.random.default_rng(7633)

    def tokens(n):
        return r.integers(0, 256, n).tolist()

    doc = Book(tokens(440), tokens(448))
    req = dict(free=doc.prefix[:8], tails=[tokens(48), tokens(48)])
    pair = SimpleNamespace(split="train", article=0, open=lambda: doc, requests=lambda: req)
    cfg = ModelArgs(
        model_type="qwen3",
        hidden_size=64,
        num_hidden_layers=36,
        intermediate_size=64,
        num_attention_heads=32,
        rms_norm_eps=1e-6,
        vocab_size=256,
        num_key_value_heads=8,
        max_position_embeddings=2048,
        rope_theta=5e6,
        head_dim=64,
        tie_word_embeddings=True,
    )
    net = Model(cfg)
    net.eval()
    mx.eval(net.parameters())
    item, proof = smoke(net, pair)
    if len(item["calls"]) != 86 or any(x["max_drift"] > 3e-5 or x["changes"] for x in proof):
        raise ArithmeticError("Unexpected drift on the small CPU test")
    rows = [
        dict(
            random_model=1,
            width=64,
            layers=36,
            requests=item["n"],
            calls=len(item["calls"]),
            first=x["first"],
            second=x["second"],
            max_drift=x["max_drift"],
            changes=x["changes"],
        )
        for x in proof
    ]
    table("mixed_synthetic", rows)
    print(rows)


if __name__ == "__main__":
    main()
