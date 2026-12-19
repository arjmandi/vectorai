"""Portable interface to the selected, frozen whole-display model."""

import json

from .data import OUT
from .views import Potential


class Planner:
    def __init__(self):
        self.model = Potential()
        self.params = json.loads((OUT / "views.json").read_text())["nested"]

    def graph(self, texts, title):
        g, f = self.model.compile(texts, title)
        v, x = self.model.estimate(g, f)
        cfg = self.params
        u = []
        for a, b, w in zip(v, x, cfg["weight"], strict=True):
            z = a - a.mean()
            s = max(1.0e-6, z.std())
            q = max(1.0e-6, b.std())
            if cfg["mix"] == 1.0:
                u.append(w * b * q ** (-cfg["scale"]))
            else:
                h = (1.0 - cfg["mix"]) * z + cfg["mix"] * b * s / q
                u.append(w * h * s ** (-cfg["scale"]))
        return g, u

    def plan(self, texts, title):
        g, u = self.graph(texts, title)
        return g.read(g.choose(u))
