"""Storage-bounded OMP comparison. Use the experiment's pinned multiplier routines."""

from dataclasses import dataclass

import numpy as np
import torch

from .matching import stabilized, tensor
from .matching_release import check, released
from .tangent import Memory

POLICIES = {"fast": (4, 2), "full": (1, 1)}


def algorithm(name):
    check(name in POLICIES)
    _, cls = released()
    k, every = POLICIES[name]
    return cls(
        nnls_iters=2,
        nnls_lower_bound=None,
        nnls_upper_bound=float(np.exp(7)),
        k_choice=k,
        nnls_interval=every,
        drop_key_beta_cutoff=-7.0,
        c2_method="lsq",
    )


@dataclass(frozen=True)
class Matrix:
    q: np.ndarray
    exp: torch.Tensor
    high: torch.Tensor
    total: torch.Tensor
    target: np.ndarray


@torch.inference_mode()
def prepare(q, source, tile=32):
    check(not source.b.any() and q.ndim == 2 and q.shape[1] == source.k.shape[1] and tile > 0)
    n, m, d = len(q), len(source.k), q.shape[1]
    k, v = tensor(source.k), tensor(source.v)
    e = torch.empty((n, m), dtype=torch.float32)
    high = torch.empty(n, dtype=torch.float32)
    total = torch.empty_like(high)
    y = torch.empty((n, v.shape[1]), dtype=torch.float32)
    for i in range(0, n, tile):
        p = slice(i, i + tile)
        a = tensor(q[p]) @ k.T
        a.mul_((1 / d) ** 0.5)
        high[p] = a.max(1).values
        a.sub_(high[p, None]).exp_()
        total[p] = a.sum(1)
        y[p] = (a / total[p, None]) @ v
        e[p] = a
    check(torch.isfinite(y).all() and (total >= 1).all())
    return Matrix(q, e, high, total, y.numpy())


def correlate(e, residual, block=1024):
    """Preserve each full inner sum. Bound memory by slicing only source columns."""
    check(e.ndim == 2 and residual.shape == (len(e),) and block > 0)
    vec = residual[:, None]
    return torch.cat([(a * vec).sum(0) for a in e.split(block, dim=1)])


@torch.inference_mode()
def support(mat, policy, size, seed, block=1024):
    solver = algorithm(policy)
    check(size > 0 and mat.exp.shape[1] >= size)
    k, interval = POLICIES[policy]
    unavailable = torch.zeros(mat.exp.shape[1], dtype=torch.bool)
    chosen = torch.empty(0, dtype=torch.long)
    current = torch.zeros_like(mat.total)
    weight = None
    iterations, drops, passes, scans = 0, 0, 0, 0
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        while True:
            while len(chosen) < size:
                count = min(size - len(chosen), k)
                corr = correlate(mat.exp, mat.total - current, block)
                corr[unavailable] = -torch.inf
                val, idx = torch.topk(corr, count)
                check(
                    torch.isfinite(val).all() and not unavailable[idx].any(),
                    "exhausted or invalid keys",
                )
                unavailable[idx] = True
                chosen = torch.cat((chosen, idx))
                sub = mat.exp[:, chosen]
                weight, _ = solver._solve_nnls(
                    sub, mat.total, weight, iterations, nnls_interval=interval
                )
                current = sub @ weight
                iterations += 1
                scans += 1
            if passes == 3:
                break

            def refit(candidates):
                return solver._nnls_pg(
                    mat.exp[:, candidates],
                    mat.total,
                    solver.nnls_iters,
                    solver.nnls_lower_bound,
                    solver.nnls_upper_bound,
                )

            weight = refit(chosen)
            keep = weight.log() >= solver.drop_key_beta_cutoff
            if keep.all():
                break
            chosen = chosen[keep]
            drops += size - len(chosen)
            check(len(chosen) > 0, "all keys pruned")
            current = mat.exp[:, chosen] @ refit(chosen)
            weight = None
            iterations += 1
            passes += 1
    beta = weight.log()
    check(len(chosen) == len(torch.unique(chosen)) == size and torch.isfinite(beta).all())
    check(int(unavailable.sum()) == size + drops and iterations == scans + passes)
    return (
        chosen.numpy(),
        beta.numpy(),
        dict(
            scans=scans,
            drops=drops,
            refills=passes,
            under=int((beta < -7).sum()),
            maximum=float(beta.max()),
        ),
    )


def values(q, target, k, b):
    e, _, total = stabilized((tensor(q) @ tensor(k).T) * (1 / q.shape[1]) ** 0.5 + tensor(b))
    v = torch.linalg.lstsq(e / total[:, None], tensor(target), driver="gels").solution
    check(torch.isfinite(v).all(), "nonfinite values")
    return Memory(k, b, v.numpy())
