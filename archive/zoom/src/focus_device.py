"""MLX verification with nested cuts, a small optional readout and irreversible early answers."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .address_kernel import kernel
from .data import OUT
from .focus_path import Focus
from .focus_run import Dispatcher, inputs, layouts, quotations
from .inside_route import join
from .inside_service import bill, features, remaining
from .split import embed, layers


def gather(x, keep):
    i = keep + x.shape[1] * np.arange(len(keep), dtype="i")[:, None]
    return x.reshape(-1, x.shape[-1])[mx.array(i)]


def transition(net, x, mask, keep, t):
    """Output positions are gathered from the residual and Q. K and V are the original input."""
    p = f"encoder.layer.{t}."
    q, k, v = mx.split(net.linear(x, p + "attention.self.qkv"), 3, axis=-1)

    def heads(h):
        return h.reshape(*h.shape[:2], net.h, net.d).transpose(0, 2, 1, 3)

    y = mx.fast.scaled_dot_product_attention(
        heads(gather(q, keep)), heads(k), heads(v), scale=net.d**-0.5, mask=mask[:, None, None, :]
    )
    a = y.transpose(0, 2, 1, 3).reshape(len(keep), keep.shape[1], -1)
    x = net.norm(
        gather(x, keep) + net.linear(a, p + "attention.output.dense"),
        p + "attention.output.LayerNorm",
    )
    b = net.linear(nn.gelu(net.linear(x, p + "intermediate.dense")), p + "output.dense")
    return net.norm(x + b, p + "output.LayerNorm")


class Forward:
    def __init__(self, net):
        if net.name != "reader" or net.layers != 12:
            raise ValueError("Unrecognized reader")
        self.net = net

    def begin(self, layout):
        a = mx.array(layout.ids)
        x = embed(self.net, a, mx.array(layout.types), mx.arange(a.shape[1]))
        return x, a != 0

    def finish(self, x, valid, start, cuts, bridge):
        net = self.net
        for t, (keep, ok) in sorted(cuts.items()):
            if t < start or t >= net.layers:
                raise ValueError("Unexpected transition")
            x = layers(net, x, valid, start, t)
            x = transition(net, x, valid, keep, t) if bridge else gather(x, keep)
            valid = mx.array(ok)
            start = t + int(bridge)
        x = layers(net, x, valid, start, net.layers)
        return np.array(net.linear(x, "qa_outputs").astype(mx.float32))

    def __call__(self, layout, bridge):
        x, valid = self.begin(layout)
        return self.finish(x, valid, 0, layout.cuts, bridge)


class Future(Forward):
    def __init__(self, net, policy):
        super().__init__(net)
        self.policy = policy
        self.cut = policy.cut()
        self.gate = policy.gate()
        f = OUT / "inside" / policy.file()
        self.size = f.stat().st_size
        self.p = p = mx.load(str(f))
        mx.eval(p)
        if p["local.weight"].shape != (64, 384) or p["coefficient"].shape != (2,):
            raise ValueError("Check internal predictor")

    def guess(self, x, z):
        # The small forecast is learned and evaluated in float32.
        p = self.p
        u = mx.fast.layer_norm(x.astype(mx.float32), None, None, 1e-5)
        h = mx.addmm(p["local.bias"], u, p["local.weight"].T) + u[:, :1] @ p["cls.weight"].T
        if self.policy.kind == "input":
            h = h + (z / 5.0) @ p["features.weight"].T
        t = mx.addmm(p["project.bias"], nn.silu(h), p["project.weight"].T)
        return u @ p["direct.weight"].T + t + p["coefficient"] * z

    def run(self, layout, logs, initial, stamp=None, record=None):
        k = self.policy.layer
        x, valid = self.begin(layout)
        x = layers(self.net, x, valid, 0, k)
        z = features(layout, logs)
        if stamp:
            stamp("prefix")
        y = np.array(self.guess(x, mx.array(z)))
        early = kernel().decode(y, layout.regions, 30)
        stop = self.gate.decide(early, initial)
        take = np.flatnonzero(~stop)
        if stamp:
            stamp("forecast")
        if record is not None:
            record.update(guess=y, stop=stop, early=early, prior=z)
        if not len(take):
            return early, bill(layout, self.policy, 0, 0, 0.0)
        region, cuts, width, captured = remaining(layout, y, take, self.cut)
        if stamp:
            stamp("focus")
        if len(take) < len(early):
            sel = mx.array(take.astype("i"))
            x = x[sel]
            valid = valid[sel]
        out = self.finish(x, valid, k, cuts, True)
        late = kernel().decode(out, region, 30)
        return join(early, stop, late), bill(layout, self.policy, len(take), width, captured)


class Adaptive(Dispatcher):
    def __init__(self, q, docs, ids, logs, width_input, forward, head, batch=32, stamp=None):
        super().__init__(q, docs, ids, logs, width_input, forward, Focus(), batch, stamp)
        self.predicted = head[:, :, :2].astype("i")

    def __call__(self, i, j, w):
        if self.stamp:
            self.stamp("decision")
        work, logs = inputs(self.q, self.docs, self.ids, self.logs, i, j, w, self.width_input)
        raw = np.empty((len(work), 6), "f")
        predicted = self.predicted[i, j]
        if self.stamp:
            self.stamp("packing")
        for take, layout in layouts(work, logs, self.rule, self.batch):
            if self.stamp:
                self.stamp("packing")
            raw[take], price = self.forward.run(
                layout, [logs[z] for z in take], predicted[take], self.stamp
            )
            self.meter.update(price)
            if self.stamp:
                self.stamp("reader")
        result = quotations(self.docs, self.ids[i, j], raw, j)
        cost = np.array([len(row[0]) for row in work])
        if self.stamp:
            self.stamp("packing")
        return result, cost
