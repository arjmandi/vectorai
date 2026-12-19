"""A terminal flag always dispatches to the whole-description predictor."""

import numpy as np

from .glide import decode
from .glimpse_live import Service, cut
from .portrait import ensure

FULL = (float("inf"),) * 4


class Live(Service):
    def __init__(self, book, method, model, policies):
        super().__init__(book, method, model)
        self.rules = {k: tuple(decode(r)) for k, r in policies.items()}
        self.rules["full"] = FULL

    def serve(self, text, task):
        self.read.begin()
        a = b = checks = 0
        if task != "full":
            for j, limit in enumerate(self.rules[task]):
                b = cut(text, j, b)
                if b == len(text):
                    break
                if limit == np.inf:
                    continue
                addr, gap = self.add(text[a:b], j)
                checks += 1
                if gap >= limit:
                    return addr, gap, j, b, self.read.charges()[2], checks
                a = b
        addr, gap = self.add(text[a:], 4)
        return addr, gap, 4, len(text), self.read.charges()[2], checks


def reference(panel, method, old, choices, task):
    from .glide import route

    tag = old["models"].get(method, method)
    d = panel.by[tag]
    limits = decode(choices[method][task]) if task != "full" else np.full(4, np.inf)
    _, stage, checks = route(d, limits)
    selectors = np.arange(panel.q), stage
    return dict(model=stage, purchases=checks, **{k: v[selectors] for k, v in d.items()})


def verify(bid, prompts, idx, results, expected):
    rows = []
    for name, data in results.items():
        d = expected[name]
        addr, margin, slot, end, visits, checks = map(np.asarray, zip(*data, strict=True))
        words = np.array([len(p[:b].split()) for p, b in zip(prompts, end, strict=True)])
        ensure(
            np.all([b == len(p) or p[b - 1].isspace() for p, b in zip(prompts, end, strict=True)])
        )
        ensure(
            np.array_equal(
                slot == 4, np.array([b == len(p) for p, b in zip(prompts, end, strict=True)])
            )
        )
        rows.append(
            dict(
                book=bid,
                method=name,
                queries=len(idx),
                words=words.sum(),
                postings=visits.sum(),
                checks=checks.sum(),
                wrong=int((addr != d["winner"][idx]).sum()),
                stage=int((slot != d["model"][idx]).sum()),
                cost=int((words != d["words"][idx]).sum()),
                visits=int((visits != d["postings"][idx]).sum()),
                gates=int((checks != d["purchases"][idx]).sum()),
                error=np.max(abs(margin - d["gap"][idx])),
            )
        )
    return rows
