"""Position and channel audit of the frozen trajectories. No codec or solver training."""

import json

import numpy as np
from common import OUTPUT, save_csv
from lexical_data import BOOK_NAMES, HELD, TRAIN, centroids, hidden, labels, states
from scipy.fft import dct

PCTS = (1, 5, 10, 25, 50, 75, 90)
GOALS = (50, 90, 99)
SPANS = (4, 16, 64, 256)


def norm2(y):
    return float(np.einsum("ij,ij->", y, y))


def spectrum(y):
    n, d = y.shape
    z = y - y.mean(axis=0)
    energy = norm2(z)
    distance = norm2(np.diff(z, axis=0)) / (n - 1)
    if energy <= 0 or n < 2:
        raise ValueError("Constant trajectory")
    coeff = dct(z, axis=0, type=2, norm="ortho", workers=1)
    nonconstant = np.einsum("ij,ij->i", coeff[1:], coeff[1:])
    np.testing.assert_allclose(nonconstant.sum(), energy, rtol=1e-10)
    fraction = np.r_[0.0, nonconstant.cumsum() / energy]
    return fraction, {
        "positions": n,
        "channels": d,
        "sum_squares": norm2(y),
        "mean_pct": 100 * (1 - energy / norm2(y)),
        "adjacent_vs_permutation": distance / (2 * energy / (n - 1)),
        **{f"need_{p}_pct": 100 * np.searchsorted(fraction, p / 100) / (n - 1) for p in GOALS},
    }


def blocked(y, span):
    start = np.arange(0, len(y), span)
    counts = np.diff(np.r_[start, len(y)])
    centered = y - y.mean(axis=0)
    sums = np.add.reduceat(centered, start, axis=0)
    e = np.sum(np.sum(sums * sums, axis=1) / counts)
    return len(start), float(e / norm2(centered))


def analyze(y, cap, book, source):
    n, d = y.shape
    curve, metrics = spectrum(y)
    header = {"book": book, "signal": source}
    ceiling = min(n, cap * 8 // d)
    metrics.update(header)
    metrics.update(
        {
            "cap": cap,
            "max_full_modes": ceiling,
            "retained_at_cap_pct": 100 * curve[max(0, ceiling - 1)],
        }
    )

    def entry(method, parameter, basis, frac):
        return {
            **header,
            "method": method,
            "parameter": parameter,
            "basis": basis,
            "retained_pct": 100 * frac,
            "permuted_expected_pct": 100 * (basis - 1) / (n - 1),
            "min_centered_rrse_pct": 100 * np.sqrt(max(0.0, 1 - frac)),
        }

    points = []
    for p in PCTS:
        count = int((n - 1) * p // 100)
        points.append(entry("cosine", p, count + 1, curve[count]))
    for span in SPANS:
        k, frac = blocked(y, span)
        points.append(entry("block", span, k, frac))
    return metrics, points


def train_reference():
    y = np.concatenate([labels(b) for b in TRAIN])
    x = np.concatenate([hidden(b) for b in TRAIN])
    ids, _, _, center = centroids(x, y)
    table = np.tile(x.mean(axis=0), (30522, 1))
    table[ids] = center
    return table


def decompose(y, ids):
    _, index, count, centers = centroids(y, ids)
    z = y - centers[index]
    energy = norm2(y - y.mean(axis=0))
    explained = np.sum(np.sum((centers - y.mean(axis=0)) ** 2, axis=1) * count)
    np.testing.assert_allclose(explained + norm2(z), energy, rtol=1e-10)
    return z, {
        "positions": len(y),
        "types": len(centers),
        "singletons": int((count == 1).sum()),
        "between_pct": 100 * explained / energy,
        "within_pct": 100 * norm2(z) / energy,
    }


def main():
    info = json.loads((OUTPUT / "lexical-shared.json").read_text())
    bank = train_reference()
    metrics, points, split = [], [], []
    for name in BOOK_NAMES:
        ids = labels(name)
        y = hidden(name)
        residual, entry = decompose(y, ids)
        split.append({"book": name, **entry})
        sources = {"hidden": y, "projected": states(name), "within_type": residual}
        if name in HELD:
            sources["training_centers"] = y - bank[ids]
        for tag, z in sources.items():
            row, chunk = analyze(z, info[name]["cap"], name, tag)
            metrics.append(row)
            points.extend(chunk)
        print(name, len(ids), flush=True)
        del y, residual, sources, z
    save_csv(OUTPUT / "position.csv", metrics)
    save_csv(OUTPUT / "position-curves.csv", points)
    save_csv(OUTPUT / "position-types.csv", split)


if __name__ == "__main__":
    main()
