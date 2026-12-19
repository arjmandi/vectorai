"""An all-depth comparison test for the continuous attention-and-count equation.

All arrays here describe one paid packet and public weights. No source labels enter.
"""

from math import sqrt

import numpy as np
import torch
from relation_attention import HEADS, SIZE, WIDTH
from relation_law import Flow

BUFFER = 1.0e-5


def tanh_envelope(radius):
    # For each hidden feature, find a slope trading off error near zero and at the edge.
    scales = np.linspace(0.0, 1.0, 101)[:, None]
    inner = np.arctanh(np.sqrt(1 - np.maximum(scales, 1.0e-12)))
    peak = np.minimum(inner, radius)
    at_edge = np.abs(np.tanh(radius) - scales * radius)
    at_peak = np.abs(np.tanh(peak) - scales * peak)
    error = np.maximum(at_edge, at_peak)
    j = error.argmin(axis=0)
    return scales[j, 0], error[j, np.arange(len(radius))]


def support(directions, points):
    """Support of a Cartesian product of convex hulls."""
    assert directions.shape[1] == points.shape[1] == HEADS * SIZE
    result = np.empty(len(directions), float)
    for i in range(0, len(directions), 256):
        s = slice(i, i + 256)
        values = np.zeros(len(directions[s]), float)
        for h in range(HEADS):
            k = slice(h * SIZE, (h + 1) * SIZE)
            values += (directions[s, k] @ points[:, k].T).max(1)
        result[s] = values
    return result


class Envelope:
    def __init__(self, flow):
        net = flow.net
        self.scale = flow.weight / sqrt(WIDTH)
        self.e = net.emit.weight.detach().double().numpy()
        self.d = net.down.weight.detach().double().numpy()
        self.up = net.up.weight.detach().double().numpy()
        self.bias = net.up.bias.detach().double().numpy()
        values = net.value.weight.detach().double().numpy()
        _, ix = np.unique(flow.g.numpy(), return_index=True)
        allowed = flow.directions[ix][flow.valid[ix]].double().numpy()
        self.points = allowed @ values.T
        radius = np.maximum(
            self.bias + support(self.up, self.points), -self.bias + support(-self.up, self.points)
        )
        self.s, self.error = tanh_envelope(radius)
        self.low = self.points.min(0)
        self.high = self.points.max(0)

    def form(self, delta, linearize):
        hidden = delta @ self.d
        lines = delta @ self.e
        if not linearize:
            return lines, np.abs(hidden).sum(1)
        coeff = hidden * self.s
        return lines + coeff @ self.up, coeff @ self.bias + np.abs(hidden) @ self.error

    def upper(self, delta, linearize, required):
        m, b = self.form(delta, linearize)
        mid = (self.low + self.high) / 2
        radius = (self.high - self.low) / 2
        easy = self.scale * (m @ mid + np.abs(m) @ radius + b)
        # Exact support is only needed if the coarse box has failed and the average could pass.
        average = self.scale * (m @ self.points.mean(0) + b)
        harder = (easy + BUFFER >= required) & (average + BUFFER < required)
        easy[harder] = self.scale * (support(m[harder], self.points) + b[harder])
        return easy


def inequalities(flow):
    p = flow.p0.numpy()
    valid = flow.valid.numpy()
    local = flow.local.numpy()
    like = flow.like.numpy()
    v = flow.directions.numpy()
    winner = np.argmax(local, axis=1)
    g = flow.g.numpy()
    repeats = np.bincount(g)[g] - 1
    i, j = np.where(valid & (np.arange(p.shape[1])[None, :] != winner[:, None]))
    a = winner[i]
    evidence = np.maximum(flow.rate * p, 1.0e-30)
    upper = np.maximum(flow.rate * p[i, j] + repeats[i], 1.0e-30)
    required = like[i, a] - like[i, j] + np.log(evidence[i, a]) - np.log(upper)
    delta = v[i, j] - v[i, a]
    return winner, i, j, delta, required


def certify(pkt, p, public):
    flow = Flow(pkt, p, public, dtype=torch.float64)
    winner, i, j, delta, right = inequalities(flow)
    envelope = Envelope(flow)
    simple = envelope.upper(delta, False, right)
    line = envelope.upper(delta, True, right)
    gap = right - np.minimum(simple, line)

    def worst(val):
        low = np.full(len(winner), np.inf)
        np.minimum.at(low, i, val)
        return low

    init = flow.local.numpy()
    initial_gap = worst(init[i, winner[i]] - init[i, j])
    lower = worst(gap)
    return dict(
        winner=winner,
        lower=lower,
        initial=initial_gap,
        passes=(lower > BUFFER) & (initial_gap > 0),
        simple=(worst(right - simple) > BUFFER) & (initial_gap > 0),
        count_only=(worst(right) > BUFFER) & (initial_gap > 0),
    )
