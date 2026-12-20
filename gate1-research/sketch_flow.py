"""Couple a paid observation of contextual states to the evolving mixed input.

The contextual map and its transpose derivative are evaluated afresh. Model
parameters are frozen. No target, source IDs, questions or answer labels enter.
"""

import torch
from cavity_law import Cavity, checked
from inverse_vjp import differentiable
from sketch_geometry import direct, frame
from surface_public import embeddings

GAIN = 2.0
STEPS = 8


def residual(net, x, positions, origin, axis, matrix, signs):
    with torch.enable_grad():
        u = x.detach().requires_grad_(True)
        y = differentiable(net, u)
        z = ((y[positions] - origin) * axis).sum(1)
        margin = (matrix @ z) * signs
        likelihood = torch.nn.functional.logsigmoid(margin).sum()
        (g,) = torch.autograd.grad(likelihood, u)
    return g.detach(), float(likelihood.detach())


class Observation(Cavity):
    def __init__(self, m, p, packet, public, matrix, signs, gain=GAIN, *, proposal=None):
        super().__init__(packet, p, public, dtype=torch.float32, policy="omit")
        if m.training or len(packet["g"]) > 1024:
            raise ValueError("Frozen short-context trial only")
        self.base_model = m.roberta
        self.axes = frame(m, self.rows.numpy(), self.local[: self.n].numpy(), len(signs), proposal)
        self.permitted = torch.as_tensor(embeddings(m))[self.rows]
        self.where = torch.as_tensor(self.axes.positions, dtype=torch.long)
        self.origin = torch.as_tensor(self.axes.center, dtype=torch.float32)
        self.axis = torch.as_tensor(self.axes.axis, dtype=torch.float32)
        self.matrix = torch.as_tensor(matrix, dtype=torch.float32)
        self.signs = torch.as_tensor(signs, dtype=torch.float32)
        self.gain = gain
        self.trace = []

    def derivative(self, q):
        v = self.permitted
        x = torch.bmm(q[: self.n, None, :], v).squeeze(1)
        g, value = residual(
            self.base_model, x, self.where, self.origin, self.axis, self.matrix, self.signs
        )
        score = torch.bmm(v, g[:, :, None]).squeeze(-1)
        return score, value

    def terms(self, q):
        base, signal = super().terms(q)
        if self.gain == 0.0:
            return base, signal
        score, value = self.derivative(q)
        self.trace.append(value)
        return base + self.gain * torch.cat((score, score[self.src])), signal

    def solve(self, mode, steps=STEPS):
        with torch.no_grad():
            if mode == "linear":
                a = self.local[: self.n].numpy()
                q = direct(a, self.axes, self.matrix.numpy(), self.signs.numpy())
                return q, dict(calls=0, trace=[])
            if mode == "single":
                q = self.transfer(self.local, "full", 0.5)
            elif mode == "frozen":
                q = self.frozen("full", 24)
            elif mode == "stack":
                q = self.local
                for _ in range(4):
                    q = self.transfer(q, "full", 0.5)
            elif mode == "field":
                q = self.evolve("full", steps)
            elif mode in ("phase", "long"):
                q = self.cascade(
                    "full", 8 if mode == "phase" else 32, "phase" if mode == "phase" else "time"
                )
            else:
                raise ValueError("Unknown observation read")
            return q[: self.n].numpy(), dict(**checked(q, self), trace=self.trace)
