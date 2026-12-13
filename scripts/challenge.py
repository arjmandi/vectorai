"""Small closed-set slope-field reading experiment, separate from the tide study."""

import argparse
import json
import random
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data/challenge"
NAMES = "ABCDEF"
COEFS = (-2, -1, -0.5, 0.5, 1, 2)
OFFSETS = (-1, 0, 1)
LIBRARY = list(product(NAMES, COEFS, COEFS, OFFSETS))
GRID = np.arange(-2, 2.1, 0.5)
SIZE = 450


def evaluate(spec, x, y):
    name, a, b, c = spec
    u, v = {
        "A": (x, y),
        "B": (x * y, x),
        "C": (x * x, y),
        "D": (x, y * y),
        "E": (x * x, y * y),
        "F": (x * y, y),
    }[name]
    return a * u + b * v + c


def generate():
    folder = FOLDER / "key.json"
    if folder.exists():
        raise FileExistsError(
            "Retain the original key when scoring. Generate a new trial in a fresh directory."
        )
    rng = random.SystemRandom()
    names = list(NAMES * 2)
    rng.shuffle(names)
    truth = [[name, rng.choice(COEFS), rng.choice(COEFS), rng.choice(OFFSETS)] for name in names]
    folder.write_text(json.dumps(truth, indent=2) + "\n")
    print(sha256(folder.read_bytes()).hexdigest())


def draw():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure

    truth = json.loads((FOLDER / "key.json").read_text())
    for page in range(2):
        fig = Figure(figsize=(SIZE * 3 / 100, SIZE * 2 / 100), dpi=100)
        FigureCanvasAgg(fig)
        for index, spec in enumerate(truth[page * 6 : page * 6 + 6]):
            col, row = index % 3, index // 3
            ax = fig.add_axes((col / 3, (1 - row) / 2, 1 / 3, 1 / 2))
            ax.set(xlim=(-2.5, 2.5), ylim=(-2.5, 2.5))
            ax.set_axis_off()
            for v in GRID:
                color = "#8793a1" if v == 0 else "#e1e6ea"
                ax.plot([-2.28, 2.28], [v, v], color=color, lw=0.7)
                ax.plot([v, v], [-2.28, 2.28], color=color, lw=0.7)
            for t in range(-2, 3):
                ax.text(t, -2.36, str(t), ha="center", va="center", fontsize=10, color="#434e5e")
                ax.text(-2.36, t, str(t), ha="center", va="center", fontsize=10, color="#434e5e")
            ax.text(
                -2.36,
                2.34,
                f"{page * 6 + index + 1:02}",
                color="#a44b12",
                fontsize=12,
                weight="bold",
                va="center",
            )
            lines = []
            for x, y in product(GRID, GRID):
                t = np.arctan(evaluate(spec, x, y))
                d = np.array([np.cos(t), np.sin(t)])
                r = np.array([x, y])
                tip = r + d * 0.175
                lines.append([r - d * 0.175, tip])
                normal = np.array([-d[1], d[0]])
                lines.append(
                    [tip - d * 0.061 + normal * 0.037, tip, tip - d * 0.061 - normal * 0.037]
                )
            ax.add_collection(
                LineCollection(lines, linewidths=1.65, colors="#14608f", capstyle="round")
            )
        fig.savefig(FOLDER / f"fields-{page + 1}.png", dpi=100)


def extract(i):
    rgb = np.array(Image.open(FOLDER / f"fields-{i // 6 + 1}.png"), dtype=int)
    blue = rgb[:, :, 2] - rgb[:, :, 0] > 55
    out = []
    for x, y in product(GRID, GRID):
        u = int((i % 3 + 0.5) * SIZE + x * 90)
        v = int(((i % 6) // 3 + 0.5) * SIZE - y * 90)
        rr, cc = np.where(blue[v - 21 : v + 21, u - 21 : u + 21])
        _, vectors = np.linalg.eigh(np.cov(cc, -rr))
        du, dv = vectors[:, -1]
        out.append(np.arctan(dv / du))
    return np.array(out)


def score():
    from scripts.benchmark import write_csv

    guesses = json.loads((FOLDER / "guesses.json").read_text())
    key = json.loads((FOLDER / "key.json").read_text())
    assert len(key) == len(guesses) == 12
    a, b = np.array(list(product(GRID, GRID))).T
    angles = np.array([np.arctan(evaluate(spec, a, b)) for spec in LIBRARY])
    # Validation on a disjoint, denser grid strictly between the plotted centres.
    xx, yy = np.meshgrid(np.linspace(-1.875, 1.875, 16), np.linspace(-1.875, 1.875, 16))
    rows = []
    for i, (truth, guess) in enumerate(zip(key, guesses, strict=True)):
        theta = extract(i)
        loss = np.mean(abs(angles - theta), axis=1)
        numeric = LIBRARY[np.argmin(loss)]
        guided = LIBRARY[np.argmin(np.where([v[0] == guess[0] for v in LIBRARY], loss, np.inf))]
        assert tuple(guess) in LIBRARY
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
    write_csv(ROOT / "results/challenge.csv", rows)
    for method in ("visual", "visual-family + fit", "geometry"):
        m = [r for r in rows if r["method"] == method]
        print(
            method,
            sum(r["family"] for r in m),
            sum(r["exact"] for r in m),
            np.mean([r["mean_deg"] for r in m]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["generate", "draw", "score"])
    action = parser.parse_args().action
    if action == "generate":
        generate()
    if action in ("draw", "generate"):
        draw()
    if action == "score":
        score()
