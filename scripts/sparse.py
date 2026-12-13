"""Harder follow-up. Fewer, shorter arrows and a much larger coefficient set."""

import json
import random
import sys
from hashlib import sha256
from itertools import product

import numpy as np
from PIL import Image
from scipy.optimize import least_squares

from scripts.benchmark import write_csv
from scripts.challenge import FOLDER, NAMES, ROOT, evaluate

KEY = FOLDER / "sparse-key.json"
GUESSES = FOLDER / "sparse-guesses.json"
GRID = np.arange(-2, 3)
SIZE = 240


def generate():
    if KEY.exists():
        raise FileExistsError(KEY)
    rng = random.SystemRandom()

    def coef():
        return rng.choice([-1, 1]) * rng.randint(2, 20) / 10

    truth = [[rng.choice(NAMES), coef(), coef(), rng.randint(-10, 10) / 10] for _ in range(12)]
    KEY.write_text(json.dumps(truth, indent=2) + "\n")
    print(sha256(KEY.read_bytes()).hexdigest())


def draw():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure

    truth = json.loads(KEY.read_text())
    fig = Figure(figsize=(SIZE * 4 / 100, SIZE * 3 / 100), dpi=100)
    FigureCanvasAgg(fig)
    for i, spec in enumerate(truth):
        ax = fig.add_axes(((i % 4) / 4, (2 - i // 4) / 3, 1 / 4, 1 / 3))
        ax.set(xlim=(-3, 3), ylim=(-3, 3))
        ax.set_axis_off()
        for v in GRID:
            color = "#a8b6c1" if v == 0 else "#e4e6ea"
            ax.plot([-2.4, 2.4], [v, v], color=color, lw=0.6)
            ax.plot([v, v], [-2.4, 2.4], color=color, lw=0.6)
            ax.text(v, -2.62, str(v), ha="center", va="center", fontsize=8, color="#434e5e")
            ax.text(-2.62, v, str(v), ha="center", va="center", fontsize=8, color="#434e5e")
        ax.text(
            -2.62, 2.65, f"{i + 1:02}", color="#a44b12", fontsize=10, weight="bold", va="center"
        )
        lines = []
        for x, y in product(GRID, GRID):
            t = np.arctan(evaluate(spec, x, y))
            d = np.array([np.cos(t), np.sin(t)])
            r = np.array([x, y])
            tip = r + d * 0.175
            lines.append([r - d * 0.175, tip])
            normal = np.array([-d[1], d[0]])
            lines.append([tip - d * 0.07 + normal * 0.05, tip, tip - d * 0.07 - normal * 0.05])
        ax.add_collection(
            LineCollection(lines, linewidths=1.15, colors="#14608f", capstyle="round")
        )
    fig.savefig(FOLDER / "sparse.png", dpi=100)


def extract(i):
    rgb = np.array(Image.open(FOLDER / "sparse.png"), dtype=int)
    blue = rgb[:, :, 2] - rgb[:, :, 0] > 55
    out = []
    for x, y in product(GRID, GRID):
        u = int((i % 4 + 0.5) * SIZE + x * 40)
        v = int((i // 4 + 0.5) * SIZE - y * 40)
        rr, cc = np.where(blue[v - 11 : v + 11, u - 11 : u + 11])
        _, vectors = np.linalg.eigh(np.cov(cc, -rr))
        du, dv = vectors[:, -1]
        out.append(np.arctan(dv / du))
    return np.array(out)


def score():
    guesses = json.loads(GUESSES.read_text())
    key = json.loads(KEY.read_text())
    assert len(key) == len(guesses) == 12
    a, b = np.array(list(product(GRID, GRID))).T
    xx, yy = np.meshgrid(np.linspace(-1.875, 1.875, 16), np.linspace(-1.875, 1.875, 16))
    rows = []
    for i, (truth, guess) in enumerate(zip(key, guesses, strict=True)):
        theta = extract(i)

        def fit(name, theta=theta):
            def loss(p):
                return np.arctan(evaluate([name, *p], a, b)) - theta

            weights = least_squares(loss, [0.0, 0.0, 0.0], bounds=([-2, -2, -1], [2, 2, 1])).x
            rounded = np.round(weights, 1)
            for k in (0, 1):
                if abs(rounded[k]) < 0.2:
                    rounded[k] = 0.2 if weights[k] >= 0 else -0.2
            return float(np.mean(loss(rounded) ** 2)), [name, *rounded.tolist()]

        options = {name: fit(name) for name in NAMES}
        numeric = min(options.values())[1]
        guided = options[guess[0]][1]
        for label, spec in [
            ("visual", guess),
            ("visual-family + fit", guided),
            ("geometry", numeric),
        ]:
            err = abs(np.arctan(evaluate(spec, xx, yy)) - np.arctan(evaluate(truth, xx, yy)))
            rows.append(
                dict(
                    panel=i + 1,
                    method=label,
                    truth=json.dumps(truth),
                    proposal=json.dumps(spec),
                    exact=int(tuple(spec) == tuple(truth)),
                    family=int(spec[0] == truth[0]),
                    mean_deg=float(np.rad2deg(err).mean()),
                    max_deg=float(np.rad2deg(err).max()),
                )
            )
    write_csv(ROOT / "results/sparse.csv", rows)
    for method in ("visual", "visual-family + fit", "geometry"):
        m = [r for r in rows if r["method"] == method]
        print(
            method,
            sum(r["family"] for r in m),
            sum(r["exact"] for r in m),
            np.mean([r["mean_deg"] for r in m]),
        )


if __name__ == "__main__":
    if sys.argv[1] == "generate":
        generate()
    if sys.argv[1] in ("draw", "generate"):
        draw()
    if sys.argv[1] == "score":
        score()
