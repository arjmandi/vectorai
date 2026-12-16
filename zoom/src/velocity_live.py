"""Stop without finishing unpurchased layers. Use a separate account per method."""

import mlx.core as mx
import numpy as np

from .folio_reader import letter_logits, read, tokens
from .spine_state import normalize
from .velocity_apply import QWEN
from .velocity_fit import DEPTHS, GAP
from .velocity_trace import limited
from .velocity_window import vector


def tile(net, banks, ids):
    if len(net.layers) != len(banks):
        raise ValueError("Check number of layers")
    groups, rem = divmod(net.args.num_attention_heads, net.args.num_key_value_heads)
    if rem:
        raise ValueError("Invalid head counts")
    h = net.model.embed_tokens(tokens(ids))
    for layer, bank in zip(net.layers, banks, strict=True):
        h = layer(h, bank.mask(len(ids), groups), bank)
    return limited(net, net.model.norm(h[:, -1:]))


def q_scores(net, h, lag, gate):
    """A four-way current readout, plus two hidden vectors only when called for."""
    current = h[:, -1:]
    raw = limited(net, net.model.norm(current))
    if gate.method == "raw":
        mx.eval(raw)
        pair = (np.zeros(1, np.float16),) * 2
    elif gate.method == "change":
        if lag is None or lag.shape != current[0, 0].shape:
            raise ValueError("Missing state")
        inputs = mx.stack([current[0, 0], lag])
        states = normalize(inputs, net.args.rms_norm_eps).astype(mx.float16)
        mx.eval(states, raw)
        pair = tuple(np.asarray(states))
    else:
        raise ValueError("Unplanned live trajectory")
    # These two predeclared methods use just the last four scores.
    observed = np.zeros((gate.stop, 4), dtype=np.float32)
    observed[-1] = np.asarray(raw)
    return vector(gate, pair, observed)


def answer(net, banks, ids, service, *, inspect=False):
    """Inspection records all offers, does not update a serving account, and is billed separately."""
    if len(net.layers) != QWEN.layers or len(banks) != len(net.layers):
        raise ValueError("Missing layers")
    if service.spec.method not in ("raw", "change"):
        raise ValueError("Check service type")
    if not inspect and not service.possible():
        original = read(net, banks, ids)
        mx.eval(original)
        service.advance(QWEN.layers)
        return np.asarray(original).astype(float), dict(stop=QWEN.layers, scores=[])
    groups, rem = divmod(net.args.num_attention_heads, net.args.num_key_value_heads)
    if rem:
        raise ValueError("Invalid head counts")
    past = {}
    scores, forecasts = [], []
    h = net.model.embed_tokens(tokens(ids))
    for d, (layer, bank) in enumerate(zip(net.layers, banks, strict=True), 1):
        h = layer(h, bank.mask(len(ids), groups), bank)
        if service.spec.method == "change" and d + GAP in DEPTHS:
            past[d] = h[0, -1]
        if d in service.gates:
            logit, score = q_scores(net, h, past.pop(d - GAP, None), service.gates[d])
            scores.append(score)
            if inspect:
                forecasts.append(logit.tolist())
            elif service.offer(score):
                service.advance(d)
                return logit, dict(stop=d, scores=scores)
    raw = letter_logits(net, net.model.norm(h))
    mx.eval(raw)
    z = np.asarray(raw).astype(float)
    if inspect:
        return z, dict(stop=QWEN.layers, scores=scores, forecasts=forecasts)
    service.advance(QWEN.layers)
    return z, dict(stop=QWEN.layers, scores=scores)
