"""Measure geometry in the supplied plot, and evaluate its candidate IVP."""

from math import exp
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage, optimize

from .affine import Affine


def arrows(mask, factor):
    """Area sample a colour mask. PCA finds direction and projection finds tail."""
    h, w = mask.shape
    pad = ((-h) % factor, (-w) % factor)
    area = (
        np.pad(mask, ((0, pad[0]), (0, pad[1])))
        .reshape((h + pad[0]) // factor, factor, -1, factor)
        .mean(axis=(1, 3))
    )
    labels, _ = ndimage.label(area > 0.16, np.ones((3, 3)))
    sx, sy = w / 8, h / 6
    records = []
    for i, region in enumerate(ndimage.find_objects(labels), 1):
        vv, uu = np.where(labels[region] == i)
        u = uu + region[1].start
        v = vv + region[0].start
        weights = area[v, u]
        if len(u) < 4 or not 100 <= weights.sum() * factor**2 <= 180:
            continue
        coords = (np.stack([u, v], axis=1) + 0.5) * factor
        if np.any(coords.min(axis=0) <= factor / 2) or np.any(
            coords.max(axis=0) >= [w - factor / 2, h - factor / 2]
        ):
            continue
        center = np.average(coords, axis=0, weights=weights)
        vals, vec = np.linalg.eigh(np.cov(coords.T, aweights=weights))
        if vals[1] < 5 * vals[0]:
            continue
        d = vec[:, -1]
        if d[0] < 0:
            d = -d
        tail = center + d * min((coords - center) @ d)
        # Grid calibrated from the repeated shaft origins in the original plot.
        col, row = np.rint((tail - [31, 25]) / 60).astype(int)
        origin = np.array([31 + 60 * col, 25 + 60 * row])
        if np.linalg.norm(tail - origin) > max(4, 1.8 * factor):
            continue
        x, y = (origin[0] - w / 2) / sx, (h / 2 - origin[1]) / sy
        theta = np.arctan2(-d[1] / sy, d[0] / sx)
        records.append([x, y, theta, (col + 2 * row) % 4 == 0])
    return np.array(records)


def fit(mask, factor):
    records = arrows(mask, factor)
    if len(records) < 20:
        raise ValueError("insufficient arrows on the calibrated lattice")
    x, y, theta, test = records.T
    test = test.astype(bool)
    design = np.array([np.ones_like(x), x, y]).T

    def residual(p):
        return np.arctan(design @ p) - theta

    p = optimize.least_squares(
        lambda p: residual(p)[~test], np.zeros(3), loss="soft_l1", f_scale=0.01
    ).x
    err = abs(np.rad2deg(residual(p)[test]))
    simple = abs(np.rad2deg(residual(np.rint(p))[test]))
    return dict(
        bin=factor,
        train=int((~test).sum()),
        test=int(test.sum()),
        coefficients=p.tolist(),
        median_deg=float(np.median(err)),
        p95_deg=float(np.percentile(err, 95)),
        candidate_median_deg=float(np.median(simple)),
        candidate_p95_deg=float(np.percentile(simple, 95)),
    )


def measure(path):
    img = np.array(Image.open(path).convert("RGB"), dtype=np.int16)
    h, w, _ = img.shape
    r, g, b = img.transpose(2, 0, 1)
    blue = (b - r > 15) & (g - r > 7)
    green = (g - b > 35) & (g - r > 2)
    if (w, h) != (1322, 950) or not green.any():
        raise ValueError("this reader is calibrated for the supplied plot only")
    fits = [fit(blue, f) for f in (1, 2, 4, 8)]
    c, a, b = map(round, fits[0]["coefficients"])
    # Assume the peak is a marked integer point. Estimate it from the top of
    # the stroke and the centre of its column, without consulting the formula.
    top = int(np.flatnonzero(green.any(axis=1))[0])
    peak_col = round(float(np.flatnonzero(green[top]).mean()))
    x0 = round((peak_col + 0.5 - w / 2) / (w / 8))
    y0 = round((h / 2 - 0.5 - float(np.flatnonzero(green[:, peak_col]).mean())) / (h / 6))
    model = Affine(a, b, c, x0, y0)
    cols = np.flatnonzero(green.any(axis=0) & ~green[-1] & ~green[0])
    x = (cols + 0.5 - w / 2) / (w / 8)
    center = np.array([np.flatnonzero(green[:, j]).mean() + 0.5 for j in cols])
    if not len(cols):
        raise ValueError("no unclipped trace columns")
    if b:
        u = -a / b
        offset = (u - c) / b
        y = u * x + offset + (y0 - u * x0 - offset) * np.exp(b * (x - x0))
    else:
        y = y0 + a / 2 * (x * x - x0 * x0) + c * (x - x0)
    predicted = h / 2 - y * (h / 6)
    err = abs(center - predicted)
    return dict(
        width=w,
        height=h,
        bytes=Path(path).stat().st_size,
        fits=fits,
        model=vars(model),
        hypothesis_bytes=len(model.dump()),
        curve_columns=len(x),
        median_px=float(np.median(err)),
        p95_px=float(np.percentile(err, 95)),
        max_px=float(max(err)),
        fraction_within_4px=float(np.mean(err <= 4)),
    )


def solver_errors():
    """Compare discretization error with a small constant bias in the slopes."""
    rows = []
    for steps in (4, 8, 16, 32, 64, 128):
        h = 2 / steps
        euler = rk = biased = 1.0
        for i in range(steps):
            t = 1 + i * h
            euler += h * (euler - t)

            def step(y, b, t=t, h=h):
                k1 = y - t + b
                k2 = y + h * k1 / 2 - (t + h / 2) + b
                k3 = y + h * k2 / 2 - (t + h / 2) + b
                k4 = y + h * k3 - (t + h) + b
                return y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6

            rk = step(rk, 0)
            biased = step(biased, 0.001)
        target = 4 - exp(2)
        rows.append(
            dict(
                steps=steps,
                euler=abs(euler - target),
                rk4=abs(rk - target),
                biased=abs(biased - target),
            )
        )
    return rows


def hypothesis(stats):
    """Conservative plot-specific acceptance gates, not a general classifier."""
    if stats["fits"][0]["candidate_p95_deg"] > 1 or stats["p95_px"] > 3:
        raise ValueError("rounded equation or anchor fails geometric checks")
    return Affine(**stats["model"]).dump()


def save_measurement(src, folder):
    import json

    geometry = measure(src)
    geometry["solver"] = solver_errors()
    (folder / "field.json").write_text(json.dumps(geometry, indent=2) + "\n")
    (folder / "field.vaf").write_bytes(hypothesis(geometry))
