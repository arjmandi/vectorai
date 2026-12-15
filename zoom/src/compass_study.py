"""One source is fitted on other books' probes without access to its future questions."""

from dataclasses import dataclass

import numpy as np

from .compass import BITS, Packet, Plan, unit
from .compass_fit import Ridge, Target, Weights, full, moments, proxies, slope
from .data import CACHE
from .tangent_data import PREVIOUS

FOLDER = CACHE / "compass"
TITLE = ("wild", "glass")
FIT_N = 2048
CHECK_N = 512


def inputs(title, channel):
    if title not in TITLE or channel not in ("v", "ids"):
        raise ValueError("Check calibration source")
    return PREVIOUS / "tmp" / f"{title}-{channel}.npy"


def calibration(title):
    return tuple(np.load(inputs(title, k), mmap_mode="r") for k in ("ids", "v"))


def probes():
    data = []
    for title, n, seed in zip(TITLE, (FIT_N, CHECK_N), (41164, 41165), strict=True):
        values = calibration(title)[1]
        idx = np.random.default_rng(seed).permutation(len(values))[:n]
        if len(idx) != n:
            raise ValueError("Incomplete panel")
        data.append(values[idx])
    return np.concatenate(data)


@dataclass(frozen=True)
class Candidate:
    mode: str
    fit: str
    depth: int
    rho: float
    correction: Weights

    @property
    def key(self):
        return f"{self.mode}-{self.fit}-{self.depth:02d}-{int(1000 * self.rho):03d}"

    def eligible(self):
        if self.mode == "none":
            return ("vector", "mean_vector" if self.fit == "slope" else "fit_vector")
        if self.fit == "words":
            return ("raw_tilt",) if self.mode == "tilt" else ("other", "raw_other")
        if self.mode == "tilt":
            return ("field", "tilt_" + self.fit)
        return ("other", "fit_" + self.mode)


def menu(plans, shared, x, y, lex, stats):
    n = y.shape[1]
    direct = plans[False]
    word = plans[True]
    for name in ("mean", "max", "tilt"):
        yield Candidate(name, "words", 16, 0.0, Weights(np.empty((n, 0)), np.zeros(n), np.ones(n)))

    for b in BITS:
        r = direct.room(b)
        yield Candidate("none", "slope", b, 0.0, slope(shared.dual, r, stats[0]))
        for rho in (0.001, 0.05):
            reg = Ridge(x, y, r, rho)
            yield Candidate("none", "fitted", b, rho, reg.direct())
        r = word.room(b)
        for tag, flag in (("slope", False), ("angular", True)):
            yield Candidate("tilt", tag, b, 0.0, slope(shared.dual, r, *stats, flag))
        for rho in (0.001, 0.05):
            reg = Ridge(x, y, r, rho)
            for name in ("mean", "max", "tilt"):
                one, adaptive = reg.corrections(lex[name])
                yield Candidate(name, "fixed", b, rho, one)
                yield Candidate(name, "fitted", b, rho, adaptive)


class Election:
    def __init__(self, shared, plans, directions, lex, reference):
        self.shared = shared
        self.plans = plans
        self.binding = shared.digest()
        self.coords = unit(directions) @ shared.query
        self.lex = lex
        self.check = Target(reference)
        self.rows = []
        self.chosen = {}

    def add(self, item):
        p = self.plans[item.mode != "none"]
        w = item.correction
        k = item.key
        before = self.check.compare(w.score(self.coords, self.lex.get(item.mode))).summary()
        blob = w.write(p, item.mode, item.depth)
        actual = Packet.read(blob, self.shared, self.binding)
        rec = Weights(actual.coef, actual.bias, actual.lam)
        final = self.check.compare(rec.score(self.coords, self.lex.get(item.mode))).summary()
        row = dict(
            candidate=k,
            mode=item.mode,
            setting=item.fit,
            bits=item.depth,
            width=w.coef.shape[1],
            penalty=item.rho,
            bytes=len(blob),
            token_block=len(p.data),
            avg_lambda=float(rec.lam.mean()),
            low_lambda=int((rec.lam == 0).sum()),
            high_lambda=int((rec.lam == 2).sum()),
            raw_error=before["error"],
            raw_overlap=before["overlap"],
            **final,
        )
        self.rows.append(row)
        key = final["selection"], k
        for tag in item.eligible():
            if tag not in self.chosen or key < self.chosen[tag][0]:
                self.chosen[tag] = (key, row, blob)


def prepare(shared, values, ids, ptr):
    digest = shared.digest()
    packets = {
        k: Plan.make(ids, ptr, len(shared.table), digest, shared.width, k) for k in [False, True]
    }
    stats = moments(values, ptr), moments(ids, ptr, shared.table)
    return packets, stats


def optimize(shared, plans, stats, directions, ref, lex, train):
    if not 0 < train < len(directions) or len(ref) != len(directions):
        raise ValueError("Invalid training split")
    trial = Election(
        shared, plans, directions[train:], {k: v[train:] for k, v in lex.items()}, ref[train:]
    )
    x = unit(directions[:train]) @ shared.query
    train_lex = {k: v[:train] for k, v in lex.items()}
    for item in menu(plans, shared, x, ref[:train], train_lex, stats):
        trial.add(item)
    return trial


def fit(shared, data, values, ids, ptr, train=FIT_N, tick=lambda name: None):
    plans, stats = prepare(shared, values, ids, ptr)
    tick("source")
    ref = full(values, ptr, data)
    tick("reference")
    lex = proxies(shared.table, ids, ptr, data)
    tick("words")
    trial = optimize(shared, plans, stats, data, ref, lex, train)
    tick("fit")
    return trial
