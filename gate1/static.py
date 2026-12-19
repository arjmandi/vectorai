"""Static inverse problems. Each function returns an actual padded record."""

import numpy as np
from hidden import trajectory_path
from record import HEADER, half, pack, packed_bytes, qsize, quantize, restore, seal


def mean_record(panel, cap):
    mean = panel.y.reshape(-1, panel.groups, panel.d).mean(axis=0)
    return seal(panel.spec("mean", 16), [half(mean)], cap)


def rrse(y, z):
    return float(np.sqrt(np.sum((y - z) ** 2) / np.sum(y**2)))


def best(panel, candidates):
    """Select by writer-side reconstruction. No semantic labels or test directions."""
    winner, best_value = None, float("inf")
    for record in candidates:
        pred = restore(record, panel.xv if panel.groups > 1 else None)
        value = rrse(panel.yv, pred)
        if value < best_value:
            best_value, winner = value, record
    if winner is None:
        raise ValueError("No feasible record")
    return winner


def assign(x, centers, chunk=8192):
    labels = []
    norm = np.sum(centers**2, axis=1)
    for i in range(0, len(x), chunk):
        scores = x[i : i + chunk] @ centers.T
        scores *= -2
        scores += norm
        labels.append(scores.argmin(axis=1))
    return np.concatenate(labels)


def centroid(x, code, k, previous):
    counts = np.bincount(code, minlength=k)
    sums = np.zeros_like(previous, dtype=np.float64)
    for j in range(x.shape[1]):
        sums[:, j] = np.bincount(code, weights=x[:, j], minlength=k)
    centers = np.where(counts[:, None] > 0, sums / counts[:, None].clip(min=1), previous)
    return centers, counts


def kmeans(x, k, seed, iterations=35, sample=None):
    """K-means++ on writer examples. Always do a final assignment of the full text."""
    rng = np.random.default_rng(seed)
    fitting = x if not sample or sample >= len(x) else x[rng.choice(len(x), sample, replace=False)]
    centers = [fitting[rng.integers(len(fitting))]]
    dist = np.full(len(fitting), np.inf)
    for _ in range(k - 1):
        diff = fitting - centers[-1]
        dist = np.minimum(dist, np.einsum("ij,ij->i", diff, diff))
        if dist.sum() <= 1e-18:
            centers.extend([centers[0]] * (k - len(centers)))
            break
        centers.append(fitting[rng.choice(len(dist), p=dist / dist.sum())])
    table = np.array(centers)
    last = None
    for _ in range(iterations):
        code = assign(fitting, table)
        if last is not None and np.array_equal(code, last):
            break
        table = centroid(fitting, code, k, table)[0]
        last = code
    code = assign(x, table)
    table, counts = centroid(x, code, k, table)
    return table, counts, code


def public_dictionary(bits):
    """One joint table derived before seeing test statements, including its type count."""
    train = np.concatenate([np.load(trajectory_path(t, "train")) for t in (2, 5, 9)])
    distinct = np.unique(train.astype("<f2"), axis=0)
    if len(distinct) <= (1 << bits):
        table = distinct
    else:
        table, _, _ = kmeans(train, 1 << bits, 10227 + bits)
    return table.astype("<f2")


def shared(panel, cap, dictionaries):
    width = min(10, (cap - HEADER.size) * 8 // panel.sites)
    table = dictionaries[width].astype(np.float64)
    ids = assign(panel.y[0], table)
    spec = panel.spec("shared", 16, len(table), width)
    return seal(spec, [pack(ids, width)], cap)


def vq_records(panel, cap):
    """Test-text centroids and indices. The entire table is charged."""
    x = panel.y[0]
    for width in range(1, min(10, (cap - HEADER.size) * 8 // len(x)) + 1):
        available = cap - HEADER.size - packed_bytes(len(x), width)
        for bits in (8, 4):
            k = min(1 << width, available // qsize(1, panel.d, bits))
            if k <= (1 << (width - 1)):
                continue
            for seed in (1037, 8475):
                table, _, _ = kmeans(x, k, seed)
                data, rounded = quantize(table, bits)
                ids = assign(x, rounded)
                yield seal(panel.spec("vq", bits, k, width), [data, pack(ids, width)], cap)


def scalar_quant(values, bits):
    """MSE-fitted symmetric uniform levels, including the one-bit sign case."""
    limit = (1 << bits) - 1
    max_error = np.full((len(values), 1), np.inf)
    best_scale = np.ones_like(max_error)
    for clip in (1.25, 2.0, 3.0, 4.0, 8.0):
        scale = np.minimum(
            np.max(np.abs(values), axis=1, keepdims=True),
            clip * np.std(values, axis=1, keepdims=True),
        ) * (2 / limit)
        for _ in range(8):
            rounded = np.rint(values / np.maximum(scale, 2**-24) + limit / 2).clip(0, limit)
            z = rounded - limit / 2
            scale = np.sum(values * z, axis=1, keepdims=True) / np.sum(z * z, axis=1, keepdims=True)
        scale = np.maximum(scale, 2**-24).astype("<f2").astype(np.float64)
        code = np.rint(values / scale + limit / 2).clip(0, limit)
        error = np.sum((values - (code - limit / 2) * scale) ** 2, axis=1, keepdims=True)
        best_scale = np.where(error < max_error, scale, best_scale)
        max_error = np.minimum(max_error, error)
    code = np.rint(values / best_scale + limit / 2).clip(0, limit).astype(int)
    return best_scale, code


def position_svd(panel, cap, *, direct=False):
    """Quantized truncated SVD or coordinate selection with the same level fitter."""
    x = panel.y[0]
    center = x.mean(axis=0).astype("<f2").astype(np.float64)
    z = x - center
    basis = (
        np.eye(panel.d)[np.argsort(-np.sum(z**2, axis=0))]
        if direct
        else np.linalg.svd(z, full_matrices=False)[2]
    )
    for bits in range(1, 9):
        ranks = [
            r
            for r in range(1, panel.d + 1)
            if HEADER.size + 2 * (panel.d + r * panel.d + r) + packed_bytes(r * len(x), bits) <= cap
        ]
        if not ranks:
            continue
        r = max(ranks)
        u = basis[:r].astype("<f2").astype(np.float64)
        scale, idx = scalar_quant(u @ z.T, bits)
        yield seal(
            panel.spec("svd", bits, r), [half(center), half(u), half(scale), pack(idx, bits)], cap
        )


def position_controls(panel, cap, dictionaries):
    return {
        "mean": mean_record(panel, cap),
        "shared_vq": shared(panel, cap, dictionaries),
        "local_vq": best(panel, vq_records(panel, cap)),
        "svd": best(panel, position_svd(panel, cap)),
        "scalar": best(panel, position_svd(panel, cap, direct=True)),
    }
