"""Observe paid, last-position trajectories. Keep the answer itself on the original path."""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from .folio_reader import letter_logits, read, tokens
from .spine_state import normalize


def limited(net, h):
    """Use a full tile containing all four candidates, with the original quantized rows."""
    table = net.model.embed_tokens
    if not net.args.tie_word_embeddings or table.weight.shape[0] < 64:
        raise ValueError("Check letter projection")
    if hasattr(table, "scales"):
        z = mx.quantized_matmul(
            h,
            table.weight[:64],
            scales=table.scales[:64],
            biases=table.biases[:64],
            transpose=True,
            group_size=table.group_size,
            bits=table.bits,
        )
    else:
        z = h @ table.weight[:64].T
    return z[0, 0, 32:36].astype(mx.float32)


@dataclass(frozen=True)
class Snapshot:
    state: np.ndarray
    small: np.ndarray
    final: np.ndarray


def trajectory(net, banks, ids):
    """The readout observes, but never changes, the full hidden states."""
    layers = len(net.layers)
    if layers < 2 or len(banks) != layers:
        raise ValueError("Incomplete model")
    groups, rest = divmod(net.args.num_attention_heads, net.args.num_key_value_heads)
    if rest:
        raise ValueError("Check grouped heads")
    last = []
    small = []
    h = net.model.embed_tokens(tokens(ids))
    for layer, bank in zip(net.layers, banks, strict=True):
        h = layer(h, bank.mask(len(ids), groups), bank)
        end = h[:, -1:]
        last.append(end[0, 0])
        small.append(limited(net, net.model.norm(end)))
    state = normalize(mx.stack(last), net.args.rms_norm_eps).astype(mx.float16)
    raw = mx.stack(small)
    final = letter_logits(net, net.model.norm(h))
    mx.eval(state, raw, final)
    return Snapshot(np.asarray(state), np.asarray(raw), np.asarray(final))


def check(net, banks, ids, reference):
    y = read(net, banks, ids)
    mx.eval(y)
    z = np.asarray(y)
    return float(np.abs(z - reference).max()), int(z.argmax() != reference.argmax())


def arrays(items):
    if not items:
        raise ValueError("No requests")
    out = {k: np.stack([getattr(s, k) for s in items]) for k in ("state", "small", "final")}
    return out


def inspect(data, n, layers, hidden):
    for k, shape, dtype in (
        ("state", (n, layers, hidden), np.float16),
        ("small", (n, layers, 4), np.float32),
        ("final", (n, 4), np.float32),
    ):
        a = data[k]
        if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise ArithmeticError("Unexpected trajectory layout or invalid value")
    last = data["small"][:, -1]
    ref = data["final"]
    error = float(np.abs(last - ref).max())
    changed = int((last.argmax(1) != ref.argmax(1)).sum())
    return error, changed
