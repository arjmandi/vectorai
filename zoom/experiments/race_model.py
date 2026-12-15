"""The isolated reference checkpoint, with an explicit one-score forward pass."""

import numpy as np
import torch

from src.data import CACHE

from .race_data import HOME, fill


def checkpoint(name, ep):
    return HOME / f"{name}-{ep}.safetensors"


def model(name="released", ep=0):
    from safetensors.torch import load_file
    from sentence_transformers import CrossEncoder

    m = CrossEncoder(str(CACHE / "ettin"), device="cpu", local_files_only=True)
    assert m[0].model.config.pad_token_id == 50283
    for p in m[0].model.embeddings.parameters():
        p.requires_grad = False
    for layer in m[0].model.layers[:3]:
        layer.requires_grad_(False)
    if name != "released":
        wt = load_file(str(checkpoint(name, ep)))
        assert sorted(wt) == sorted(k for k, v in m.named_parameters() if v.requires_grad)
        m.load_state_dict(wt, strict=False)
    return m.eval()


def forward(net, tokens):
    x = torch.from_numpy(fill(tokens))
    z = net[0].model(input_ids=x, attention_mask=(x != 50283).long()).last_hidden_state[:, 0]
    z = net[2].activation_function(net[2].linear(z))
    z = net[3].norm(z)
    return net[4].linear(z)[:, 0]


@torch.inference_mode()
def predict(net, tokens, batch=16):
    order = np.argsort(np.array(list(map(len, tokens))), kind="stable")
    values = np.empty(len(order), "f")
    for j in range(0, len(order), batch):
        ix = order[j : j + batch]
        values[ix] = forward(net, [tokens[k] for k in ix]).numpy()
    assert np.isfinite(values).all()
    return values
