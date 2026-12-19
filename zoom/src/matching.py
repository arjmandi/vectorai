"""Whole-book, single-head adapters. Inputs are unmasked local MiniLM projections."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve, lstsq

from .matching_release import check, released
from .rays_score import Observed
from .tangent import Memory
from .tangent_remove import best, eliminate, nonnegative

SIZES = (128, 256)
FORMATS = {128: "f", 256: "e"}
RIDGES = (1e-6, 1e-4, 1e-2, 1.0)
SELECTORS = ("rms", "surgeon")
TASKS = ("balanced", "ordinary")


@dataclass(frozen=True)
class Survey:
    q: np.ndarray
    target: np.ndarray
    high: np.ndarray
    total: np.ndarray
    rms: np.ndarray
    removal: np.ndarray


def tensor(x):
    return torch.from_numpy(np.ascontiguousarray(x, dtype="f"))


def stabilized(x):
    high = x.max(dim=1).values
    e = (x - high[:, None]).exp()
    return e, high, e.sum(dim=1)


@torch.inference_mode()
def survey(q, source, block=24):
    """Stream reductions. Keep the original per-query maximum for the multiplier fit."""
    check(q.ndim == 2 and q.shape[1] == source.k.shape[1] and np.isfinite(q).all())
    check(not source.b.any() and block > 0 and len(q) > 0)
    k, v = tensor(source.k), tensor(source.v)
    n, m, d = len(q), len(k), k.shape[1]
    target = torch.empty((n, v.shape[1]), dtype=torch.float32)
    total = torch.empty(n, dtype=torch.float32)
    high = torch.empty_like(total)
    squared = torch.zeros(m, dtype=torch.float64)
    removal = torch.zeros_like(squared)
    norm = (v * v).sum(dim=1)
    for i in range(0, n, block):
        part = slice(i, i + block)
        e, high[part], total[part] = stabilized((tensor(q[part]) @ k.T) * (1 / d) ** 0.5)
        p = e / total[part, None]
        y = p @ v
        target[part] = y
        squared.add_((p * p).sum(dim=0, dtype=torch.float64))
        # KV-Surgeon Appendix B, including its floor in the squared denominator.
        dist = (y @ v.T).mul_(-2).add_(norm).add_((y * y).sum(dim=1, keepdim=True)).clamp_min_(0)
        e.copy_(p).neg_().add_(1).square_().add_(0.001)
        dist.mul_(p.square_()).div_(e)
        removal.add_(dist.sum(dim=0, dtype=torch.float64))
    s = Survey(
        q,
        target.numpy(),
        high.numpy(),
        total.numpy(),
        (squared / n).sqrt().numpy(),
        removal.numpy(),
    )
    check(all(np.isfinite(a).all() for a in vars(s).values()) and (s.total >= 1).all())
    return s


def columns(data, source, idx):
    # Recompute only the retained exponentials, never a dense matrix for the book.
    product = tensor(data.q) @ tensor(source.k[idx]).T
    return (product * (1 / data.q.shape[1]) ** 0.5 - tensor(data.high)[:, None]).exp().numpy()


def select(data, source, method, size):
    check(0 < size < len(source.k) and method in SELECTORS)
    if method == "rms":
        return best(data.rms, size)
    # Block inverse downdates are equivalent to recomputing the conditional fit.
    pool = best(data.removal, min(len(source.k), 4 * size))
    p = columns(data, source, pool).astype("d") / data.total[:, None]
    y = data.target.astype("d")
    gamma = np.sqrt(np.mean(np.sum(y * y, axis=1)))
    rhs = np.column_stack([y, np.full(len(y), gamma)])
    keep, _, _ = eliminate(p, rhs, size, 0.01 * np.sum(p * p) / len(pool), block=32)
    return pool[keep]


def fit_bias(data, source, idx, method, seed):
    cls, _ = released()
    m = tensor(columns(data, source, idx))
    bounds = (0.05, 20.0) if method == "rms" else (np.exp(-3.0), np.exp(3.0))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        w = cls._nnls_pg(m, tensor(data.total), 2, *bounds)
    check(torch.isfinite(w).all().item())
    return w.log().numpy()


def compact(data, source, idx, method, seed):
    """Released weight solver and demo least squares on the selected support."""
    k = source.k[idx]
    b = fit_bias(data, source, idx, method, seed)
    x = tensor(data.q) @ tensor(k).T
    e, _, total = stabilized(x * (1 / data.q.shape[1]) ** 0.5 + tensor(b))
    a = e / total[:, None]
    # Dense reference is the QA demo solver. Surface any rank failure.
    v = torch.linalg.lstsq(a, tensor(data.target), driver="gels").solution
    return Memory(k, b, v.numpy())


def prepare(mem):
    """Never clip and never substitute a valid variant under an original label."""
    dtype = FORMATS[len(mem.k)]
    if any(np.abs(a).max() > np.finfo(dtype).max for a in (mem.k, mem.v, mem.b)):
        return None
    deployed = mem.cast(dtype)
    check(deployed.size == 33280)
    return deployed


def match_total(b, length):
    z = b.astype("d")
    return z + np.log(length / np.exp(z).sum())


def evaluate(q, memory):
    logits = np.asarray(q, "d") @ memory.k.astype("d", copy=False).T
    logits *= 1 / np.sqrt(q.shape[1])
    logits += memory.b.astype("d", copy=False)
    high = logits.max(axis=1)
    logits -= high[:, None]
    np.exp(logits, out=logits)
    total = logits.sum(axis=1)
    y = (logits / total[:, None]) @ memory.v.astype("d", copy=False)
    return Observed(y, high + np.log(total))


def teacher(q, source, block=24):
    """Independent double-precision reference, without approximate field integration."""
    full = source.cast("d")
    parts = [evaluate(q[i : i + block], full) for i in range(0, len(q), block)]
    return Observed(np.concatenate([t.y for t in parts]), np.concatenate([t.z for t in parts]))


def refit(q, target, k, b, prior):
    d = np.asarray(q, "d") @ np.asarray(k, "d").T / np.sqrt(k.shape[1]) + b
    d -= d.max(axis=1, keepdims=True)
    np.exp(d, out=d)
    d /= d.sum(axis=1, keepdims=True)
    y = target.astype("d")
    v = prior.astype("d")
    yield "qr", lstsq(d, y, lapack_driver="gelsy")[0]
    gram = d.T @ d
    rhs = d.T @ (y - d @ v)
    for ridge in RIDGES:
        a = gram.copy()
        a.flat[:: len(a) + 1] += ridge * np.trace(gram) / len(gram)
        yield f"r{ridge:g}", v + cho_solve(cho_factor(a), rhs)


def variations(data, source, idx, method, seed):
    """Retain the original and the zero-mass shift separately from every wider setting."""
    base = compact(data, source, idx, method, seed)
    n = len(source.k)
    yield "published", base
    yield "shift", Memory(base.k, match_total(base.b, n), base.v)
    m = columns(data, source, idx).astype("d")
    avg = n / len(idx)
    adjusted = nonnegative(m, data.total.astype("d") / avg) * avg
    wide = nonnegative(m / data.total[:, None], np.ones(len(m)), -7.0, 12.0)
    for label, bias in [
        ("raw", base.b.astype("d")),
        ("scaled", np.log(adjusted)),
        ("relative", match_total(np.log(wide), n)),
        ("uniform", np.full(len(idx), np.log(avg))),
    ]:
        for tag, v in refit(data.q, data.target, base.k, bias, source.v[idx]):
            yield label + "_" + tag, Memory(base.k, bias, v)
