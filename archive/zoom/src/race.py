"""Learn an ordering from the expected survival of the complete evidence prefix."""

import numpy as np


def nominees(logits, protected=32, width=96):
    x = np.asarray(logits, "d")
    if x.ndim != 2 or not (0 <= protected <= width <= x.shape[1]) or not np.isfinite(x).all():
        raise ValueError("Check shortlist size and finite scores")
    idx = np.argsort(-x, axis=1, kind="stable")
    eligible = (idx < protected) | (np.cumsum(idx >= protected, axis=1) <= width - protected)
    return idx[eligible].reshape(len(x), width).astype("i")


def survival(z, cost, required, means, individual=False, normalized=False):
    """Exact mean prefix utility for disjoint groups of identical shape.

    z is [batch, sites], with the first 'required' columns positive. Each mean
    denotes one independently evaluated patience scale in words. If individual,
    return the same utility per needed address, counting other positives in cost.
    Use binary64 even under a reduced precision encoder. No unstable alternating
    sums. The small-group enumeration is intentional, never applied to a book.
    Normalization removes the unavoidable cost of the required positions.
    """
    import torch

    if z.ndim != 2 or z.shape != cost.shape or not 1 <= required <= min(8, z.shape[1]):
        raise ValueError("Invalid group shape")
    b, n = z.shape
    if n - (1 if individual else required) > 14:
        raise ValueError("Use small contrast sets only")
    z, cost = z.double(), cost.double()
    scale = torch.as_tensor(means, device=z.device, dtype=z.dtype)
    if (
        scale.ndim != 1
        or scale.numel() == 0
        or not torch.isfinite(scale).all()
        or not torch.isfinite(z).all()
        or not torch.isfinite(cost).all()
        or (scale <= 0).any()
        or (cost <= 0).any()
    ):
        raise ValueError("Expected finite scores and strictly positive costs and means")
    if individual:
        perm = torch.arange(n, device=z.device)
        ix = torch.stack([perm.roll(-i) for i in range(required)])
        out = survival(
            z[:, ix].reshape(-1, n), cost[:, ix].reshape(-1, n), 1, scale, normalized=normalized
        )
        return out.reshape(b, required, -1).transpose(1, 2)
    if torch.any((z.amax(1) - z.amin(1)) * required > 620):
        raise ValueError("Rate spread exceeds the supported range")
    rate = (z - z.amax(1, keepdim=True)).exp()
    p, q = rate[:, :required], rate[:, required:]
    k = n - required
    bits = (
        torch.arange(1 << k, device=z.device)[:, None]
        .bitwise_right_shift(torch.arange(k, device=z.device))
        .bitwise_and(1)
        .double()
    )
    r = q @ bits.T
    # Conditional on the set of blockers, all positives must arrive before
    # any of them. The next positive clock removes precisely its own index.
    dp = [torch.ones_like(r)]
    sums = [torch.zeros_like(p[:, :1])]
    for mask in range(1, 1 << required):
        index = (mask & -mask).bit_length() - 1
        sums.append(sums[mask ^ (1 << index)] + p[:, index : index + 1])
        num = sum(p[:, j : j + 1] * dp[mask ^ (1 << j)] for j in range(required) if (mask >> j) & 1)
        dp.append(num / (sums[-1] + r))
    t = cost[:, None, :] / scale[None, :, None]
    u = t[:, :, required:]
    # A negative blocks with probability 1-exp(-cost / mean). One log sum
    # for each independent set. Positive costs are always incurred.
    if not torch.isfinite(t).all() or (t <= 0).any():
        raise ValueError("Check representability of the discount")
    log_weight = (-torch.expm1(-u)).log() @ bits.T - u @ (1 - bits.T)
    probability = (log_weight.exp() * dp[-1][:, None, :]).sum(2)
    if normalized:
        return probability
    return probability * (-t[:, :, :required].sum(2)).exp()


def loss(z, cost, required, kind):
    """Direct cross entropy or a combination with the full evidence target."""
    import torch

    if not 1 <= required < z.shape[1]:
        raise ValueError("Need both classes")
    pos = z[:, :required]
    rival = torch.logsumexp(z[:, required:], dim=1, keepdim=True)
    direct = torch.nn.functional.softplus(rival - pos).mean(1)
    if kind == "direct":
        return direct
    if kind != "survival":
        raise ValueError("Unknown race criterion")
    # Normalize by the oracle survival exp(-positive_cost/b) before discounting.
    means = (128, 256, 512, 1024)
    value = survival(z, cost, required, means, normalized=True)
    penalty = -value.log().mean(1)
    return 0.5 * direct + penalty


def negatives(logits, positive, rng):
    """Challenge with four strong neighbours, two medium and one deep proposal."""
    x = np.asarray(logits)
    p = np.asarray(positive)
    if x.shape != p.shape or x.ndim != 1 or p.dtype != np.bool_ or (~p).sum() < 65:
        raise ValueError("Check negative group")
    rank = np.argsort(-x, kind="stable")
    rank = rank[~p[rank]]
    return np.concatenate(
        [
            rank[:2],
            rng.choice(rank[2:12], 2, replace=False),
            rng.choice(rank[12:64], 2, replace=False),
            rng.choice(rank[64:], 1),
        ]
    )
