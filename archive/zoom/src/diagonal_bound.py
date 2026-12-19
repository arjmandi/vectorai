"""Integer outward bound for logits at any span of a reviewed network."""

import math


def quantized(tensor, unit):
    # IEEE binary32 coefficients times an exact power of two, computed in binary64.
    x = (tensor.detach().double().abs() * unit).ceil()
    if not x.isfinite().all() or x.max().item() >= 1 << 61:
        raise ArithmeticError("Coefficient out of range")
    return x.long().tolist()


def dot(u, v):
    return sum(a * b for a, b in zip(u, v, strict=True))


def upper(layer, places=24):
    """Integer numerator and denominator. Every term rounds away from zero."""
    if type(places) is not int or not 1 <= places <= 32:
        raise ValueError("Invalid scale")
    q = 1 << places
    e, conv, score = layer
    norm = e.layer_norm
    if norm.eps <= 0 or conv.groups != 1:
        raise ValueError("Unsupported normalization or grouped convolution")
    gamma, beta = quantized(norm.weight, q), quantized(norm.bias, q)
    k = quantized(conv.weight.flatten(2).transpose(1, 2), q)
    h = len(gamma)
    out = []
    for taps, bias in zip(k, quantized(conv.bias, q), strict=True):
        bound = bias * q
        for w in taps:
            m = h * sum((a * b) ** 2 for a, b in zip(gamma, w, strict=True))
            r = math.isqrt(m)
            bound += r + (r * r != m) + dot(w, beta)
        out.append(bound)
    for dep, linear in enumerate((score.linear1, score.linear2), start=2):
        weights = quantized(linear.weight, q)
        bias = quantized(linear.bias, q)
        out = [dot(row, out) + z * q**dep for row, z in zip(weights, bias, strict=True)]
    (num,) = out
    return num, q**4
