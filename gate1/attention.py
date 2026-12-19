"""Static controls that must pay for keys, values, masses and both SVD factors."""

import numpy as np
from budget import ridge
from record import HEADER, half, qsize, quantize, seal
from static import best, centroid, kmeans, mean_record


def affine_candidates(panel, cap):
    g, p, d = panel.groups, panel.p, panel.d
    fit = [ridge(panel.x[:, j], panel.y[:, j]) for j in range(g)]
    w, bias = (np.stack(t) for t in zip(*fit, strict=True))
    for bits in (8, 6, 4):
        if HEADER.size + qsize(g * d, p, bits) + 2 * g * d <= cap:
            yield seal(panel.spec("affine", bits, d), [quantize(w, bits)[0], half(bias)], cap)


def reduced_candidates(panel, cap):
    g, p, d = panel.groups, panel.p, panel.d
    fit = [ridge(panel.x[:, j], panel.y[:, j]) for j in range(g)]
    w = np.stack([t[0] for t in fit])
    x0, y0 = panel.x.mean(axis=0), panel.y.mean(axis=0)
    response = (panel.x - x0).transpose(1, 0, 2) @ w.transpose(0, 2, 1)
    vt = np.linalg.svd(response, full_matrices=False)[2]
    for bits in (8, 6, 4):
        ranks = [
            r
            for r in range(1, min(p, d) + 1)
            if HEADER.size + qsize(g * r, p, bits) + qsize(g * d, r, bits) + 2 * g * d <= cap
        ]
        if not ranks:
            continue
        r = max(ranks)
        u = vt[:, :r]
        a, rounded_a = quantize(u @ w, bits)
        b, rounded_b = quantize(u.transpose(0, 2, 1), bits)
        bias = y0 - ((rounded_b @ rounded_a) @ x0[..., None])[..., 0]
        yield seal(panel.spec("reduced", bits, r), [a, b, half(bias)], cap)


def kv_size(s):
    g, p, d, m, r, bits = s.groups, s.p, s.d, s.m, s.rank, s.bits
    size = HEADER.size + 2 * g * m
    if s.kind == "kv":
        return size + qsize(g * m, p, bits) + qsize(g * m, d, bits)
    if s.kind == "kvsvd":
        return size + qsize(g * m, r, bits) + qsize(g * r, p + d, bits) + 2 * g * (p + d)
    raise ValueError("Wrong KV layout")


def kv_spec(panel, cap, bits, rank=0):
    layout = "kvsvd" if rank else "kv"
    m = 1
    while kv_size(panel.spec(layout, bits, m + 1, rank)) <= cap:
        m += 1
    spec = panel.spec(layout, bits, m, rank)
    if kv_size(spec) > cap or m <= rank:
        raise ValueError("No feasible KV record")
    return spec


def kv_wire(s, k, v, log_mass, cap):
    if s.kind == "kv":
        parts = [quantize(k, s.bits)[0], quantize(v, s.bits)[0]]
    else:
        z = np.concatenate([k, v], axis=-1)
        mean = z.mean(axis=1, keepdims=True)
        left, singular, right = np.linalg.svd(z - mean, full_matrices=False)
        parts = [
            quantize(left[:, :, : s.rank] * singular[:, None, : s.rank], s.bits)[0],
            quantize(right[:, : s.rank], s.bits)[0],
            half(mean),
        ]
    return seal(s, parts + [half(log_mass)], cap)


def prototypes(ks, vs, m, cluster):
    keys, values, mass = [], [], []
    for j in range(ks.shape[1]):
        k, v = ks[:, j].astype(np.float64), vs[:, j].astype(np.float64)
        if cluster:
            centers, counts, code = kmeans(k, m, 594 + j, iterations=12, sample=12288)
            y = centroid(v, code, m, np.zeros((m, v.shape[1])))[0]
            keys.append(centers)
            values.append(y)
            mass.append(np.log(counts.clip(min=1) / counts.mean()))
        else:
            ids = np.random.default_rng(7463 + j).choice(len(k), size=m, replace=False)
            keys.append(k[ids])
            values.append(v[ids])
            mass.append(np.zeros(m))
    return np.stack(keys), np.stack(values), np.stack(mass)


def refit(panel, k, logmass, penalty):
    """Fit values given the actual quantized keys and log weights."""
    matrices = []
    for j in range(panel.groups):
        logits = panel.x[:, j] @ k[j].T / np.sqrt(panel.p) + logmass[j]
        a = np.exp(logits - logits.max(axis=1, keepdims=True))
        a /= a.sum(axis=1, keepdims=True)
        w, c = ridge(a, panel.y[:, j], penalty)
        matrices.append(w.T + c)
    return np.stack(matrices)


def kv_controls(panel, cap, ks, vs):
    candidates = {name: [] for name in ("sample_quant", "cluster", "kv_svd", "refit")}
    for bits in (8, 4):
        for rank in (0, 8):
            spec = kv_spec(panel, cap, bits, rank)
            if not rank:
                sample = prototypes(ks, vs, spec.m, False)
                candidates["sample_quant"].append(kv_wire(spec, *sample, cap))
            k, v, logmass = prototypes(ks, vs, spec.m, True)
            if rank:
                candidates["kv_svd"].append(kv_wire(spec, k, v, logmass, cap))
            else:
                candidates["cluster"].append(kv_wire(spec, k, v, logmass, cap))
                keys = quantize(k, bits)[1]
                prior = logmass.astype("<f2").astype(np.float64)
                for penalty in (0.001, 0.02):
                    values = refit(panel, keys, prior, penalty)
                    candidates["refit"].append(kv_wire(spec, keys, values, prior, cap))
    return {key: best(panel, pool) for key, pool in candidates.items()}


def novel_controls(panel, cap, ks, vs):
    return {
        "mean": mean_record(panel, cap),
        "affine": best(panel, affine_candidates(panel, cap)),
        "reduced": best(panel, reduced_candidates(panel, cap)),
        **kv_controls(panel, cap, ks, vs),
    }
