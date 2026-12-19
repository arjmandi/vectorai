"""Paired training schedules and losses for the small contextual encoders."""

import math
import time
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch

from .twins_data import QUERY, validate_codes
from .twins_means import Panel, passage_data, question_data
from .twins_model import loss
from .vertex_data import titles

CAPACITY = 4096
MAX_EPOCHS = 6
SEED = 46614
WARM = 150
LR = 0.0015


def step_size(i, count):
    if count <= WARM or i < 1 or i > count:
        raise ValueError("Check step schedule")
    if i <= WARM:
        return LR * i / WARM
    return LR * (0.1 + 0.45 * (1 + math.cos(math.pi * (i - WARM) / (count - WARM))))


def background(books, rng):
    x = []
    y = []
    sizes = []
    for p in books.values():
        u = rng.choice(len(p.size), min(len(p.size), 256), replace=False)
        z, v, g = p.get(u)
        x.append(z[g])
        y.append(v[g])
        sizes.append(p.size[u])
    return Panel(np.concatenate(x), np.concatenate(y), np.r_[0, np.cumsum(np.concatenate(sizes))])


def seeds(document):
    n = SEED + int(document)
    return (
        n,
        np.random.default_rng(n + 1),
        np.random.default_rng(n + 2),
        np.random.default_rng(n + 3),
    )


def requests(n):
    if n < QUERY:
        raise ValueError("Questions missing")
    return np.r_[np.arange(n), np.tile(np.arange(QUERY), 7)]


def schedule(sources, document, rng):
    names = sorted(sources)
    return [
        (int(b), i)
        for b in rng.permutation(names)
        for i in sources[b].batches(
            np.arange(len(sources[b].size)) if document else requests(len(sources[b].size)),
            CAPACITY,
            rng,
        )
    ]


def data(document):
    books = {b: passage_data(b) for b in titles("train")}
    if sum(len(p.size) for p in books.values()) != 61713:
        raise ValueError("Unexpected document count")
    q = question_data()
    n, a, b, c = seeds(document)
    if document:
        source = books
        probe = Panel(q.ids[: q.ptr[QUERY]], q.y[: q.ptr[QUERY]], q.ptr[: QUERY + 1])
    else:
        source = {0: q}
        probe = background(books, c)
    plans = [schedule(source, document, a) for _ in range(MAX_EPOCHS)]
    return n, source, probe, plans, b


def minibatch(panel, which, other, probes, document, table):
    x, y, a = panel.get(which)
    vis = a if document else validate_codes(x, False)
    _, w, b = other.get(probes)
    return (
        table[torch.from_numpy(x.astype(np.int64))],
        torch.from_numpy(vis),
        torch.from_numpy(y.astype("f")),
        torch.from_numpy(a),
        torch.from_numpy(w.astype("f")),
        torch.from_numpy(b),
    )


@dataclass
class Trainer:
    model: object
    table: torch.Tensor
    mode: str
    steps: int
    current: int = 0

    def __post_init__(self):
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=LR, weight_decay=0.01)

    def update(self, pack):
        x, vis, y, ok, w, b = pack
        self.optimizer.zero_grad(set_to_none=True)
        self.current += 1
        factor = step_size(self.current, self.steps)
        for group in self.optimizer.param_groups:
            group["lr"] = factor
        pred = self.model(x, vis)
        objective, parts = loss(self.mode, pred, y, ok, w, b, self.model.document)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        return factor, float(objective.detach()), parts.numpy()

    def epoch(self, num, plan, source, probe, rng):
        now = time.perf_counter()
        stamp = sha256()
        total = positions = examples = 0
        means = np.zeros(6)
        for j, (book, which) in enumerate(plan, 1):
            ids = rng.integers(len(probe.size), size=4)
            stamp.update(np.array([book, len(which)], dtype="<i4").tobytes())
            stamp.update(which.astype("<i4").tobytes())
            stamp.update(ids.astype("<i4").tobytes())
            batch = minibatch(source[book], which, probe, ids, self.model.document, self.table)
            lr, objective, detail = self.update(batch)
            n = int(batch[3].sum())
            positions += n
            means[0] += objective * n
            means[1:] += detail * n
            total += int(batch[3].numel())
            examples += len(which)
            if j in (1, len(plan)) or j % 200 == 0:
                print(
                    self.mode,
                    self.model.document,
                    num,
                    j,
                    len(plan),
                    round(time.perf_counter() - now, 3),
                    round(float(means[0] / positions), 6),
                    flush=True,
                )
        if not np.isfinite(means).all() or total > len(plan) * CAPACITY:
            raise ValueError("Invalid training run")
        stats = dict(
            zip(
                ("loss", "vector", "value", "whole", "gap", "switch"),
                means / positions,
                strict=True,
            )
        )
        if self.mode == "vector":
            for k in ("value", "whole", "gap", "switch"):
                stats[k] = ""
        return dict(
            role="document" if self.model.document else "query",
            mode=self.mode,
            epoch=num,
            examples=examples,
            positions=positions,
            padded=total,
            batches=len(plan),
            rate=lr,
            **stats,
            seconds=time.perf_counter() - now,
            plan=stamp.hexdigest(),
        )
