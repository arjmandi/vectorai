"""Matched work for all single-unit changes in an ordered match."""

import sys
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from time import perf_counter_ns

import numpy as np

from src.distinction_labels import encode, masks, words
from src.native import extension
from src.portrait import ensure
from src.velocity_store import check_seals

from .common import write
from .reader_replay import compare, records

ROUNDS = 5
NAMES = ("dense", "replay", "join")
KINDS = ("words", "codes")
LENGTHS = (1, 64, 65, 1025, 8193)
STRESS = {"repeats": 4, "mixed": 151, "sparse": 35000}


@dataclass
class Problem:
    name: str
    domain: str
    units: list
    target: tuple
    active: np.ndarray
    expected: str = ""

    def __post_init__(self):
        self.x, self.p, self.y = encode(self.units, self.target)
        ensure(
            self.active.dtype == bool
            and self.active.ndim == 2
            and self.active.shape[1] == len(self.units)
        )
        self.reps = 3 if len(self.y) <= 512 else 1

    def execute(self, fn, kind):
        if kind == "codes":
            return fn(self.x, self.p, self.y, self.active)
        ensure(kind == "words")
        return fn(*encode(self.units, self.target), self.active)

    def verify(self, gain, base):
        ensure(
            gain.shape == self.active.shape
            and base.shape == (len(gain),)
            and (gain >= 0).all()
            and (gain <= np.diff(self.p)).all()
            and (base >= 0).all()
            and (base <= len(self.y)).all()
        )
        digest = sha256(gain.tobytes()).hexdigest()
        if self.expected:
            ensure(self.expected == digest)
        else:
            self.expected = digest
        return sha256(base.tobytes()).hexdigest()

    def detail(self):
        n = len(self.units)
        m = len(self.target)
        return dict(
            case=self.name,
            domain=self.domain,
            units=n,
            source=len(self.x),
            reference=m,
            draws=len(self.active),
            visible=int(self.active.sum()),
            comparisons=self.active.size,
            reps=self.reps,
            dense=(n + 1) * (m + 1) * 4,
            replay=0,
            join=(n + 1) * max(1, (m + 63) // 64) * 8,
            label_sha=self.expected,
        )


def from_shelf():
    from .distinction_fit import Estimate, Forecast, inputs, load, targets

    est = Estimate()
    table = Forecast("flow")
    for row in records("distinction_margins"):
        bid = row["book"]
        j = int(row["chapter"]) - 1
        ed = load("train", bid)
        a = inputs("train", bid, ed, table, est)
        part = slice(*a.ranges[j])
        units = ed.units()
        groups = [words(units[v]) for v in a.order[part]]
        ref = words(targets("train", bid)["chapters"][j][0])
        active = masks(a.prior[part], a.cost[part], np.random.default_rng(9987 + int(bid)))
        case = Problem("b" + bid, "chapters", groups, ref, active, row["label_sha"])
        desc = case.detail()
        for key in ("units", "source", "reference", "draws", "comparisons"):
            ensure(desc[key] == int(row[key]))
        yield case


def stress(length, name, n=96):
    size = STRESS[name]
    rng = np.random.default_rng([664381, size, length, n])

    def text(m):
        return tuple(str(z) for z in rng.integers(0, size, m))

    groups = [text(i) for i in rng.integers(1, 20, n)]
    target = text(length)
    levels = np.array([0, 0.02, 0.10, 0.50, 1])
    active = rng.random((1, n)) < levels[:, None]
    return Problem(name + str(length), name, groups, target, active)


def engines():
    alternatives = extension("ordered_alternatives")
    return dict(
        dense=alternatives.dense, replay=alternatives.replay, join=extension("ordered_margins").all
    )


def collect(cases, rounds=ROUNDS):
    rng = np.random.default_rng(8193742)
    methods = engines()
    summary = []
    stamps = []
    for p in cases:
        for i, fn in enumerate(methods.values()):
            g, b = p.execute(fn, "words")
            base = p.verify(g, b)
            if i == 0:
                reference = (g, b)
            else:
                ensure(np.array_equal(reference[0], g) and np.array_equal(reference[1], b))
        summary.append(dict(**p.detail(), base_sha=base))
    keys = list(product(KINDS, NAMES))
    index = {r["case"]: r for r in summary}
    for r in range(rounds):
        for pos, k in enumerate(rng.permutation(len(cases))):
            p = cases[k]
            for j, i in enumerate(rng.permutation(len(keys))):
                kind, name = keys[i]
                fn = methods[name]
                t = perf_counter_ns()
                for _ in range(p.reps):
                    g, b = p.execute(fn, kind)
                ns = perf_counter_ns() - t
                ensure(ns > 0 and p.verify(g, b) == index[p.name]["base_sha"])
                stamps.append(
                    dict(
                        round=r,
                        case_order=pos,
                        call_order=j,
                        case=p.name,
                        kind=kind,
                        method=name,
                        ns=ns,
                    )
                )
        print("round", r, len(stamps), flush=True)
    return summary, stamps


def describe(summary, stamps, rounds=ROUNDS):
    cases = {v["case"]: v for v in summary}
    ensure(len(summary) == len(cases) > 0)
    keys = set(product(range(rounds), cases, KINDS, NAMES))
    observed = defaultdict(list)
    for t in stamps:
        r, name, kind, m = int(t["round"]), t["case"], t["kind"], t["method"]
        ensure((r, name, kind, m) in keys)
        keys.remove((r, name, kind, m))
        ms = int(t["ns"]) * 1e-6 / int(cases[name]["reps"])
        ensure(ms > 0)
        observed[name, kind, m].append((r, ms))
    ensure(not keys)
    rows = []
    for dom, kind in product(sorted({v["domain"] for v in summary}), KINDS):
        part = [v for v in summary if v["domain"] == dom]

        def totals(k, part=part):
            return sum(int(v[k]) for v in part)

        med = {}
        durations = {}
        for m in NAMES:
            values = np.array([[v for _, v in sorted(observed[t["case"], kind, m])] for t in part])
            durations[m] = np.median(values, axis=1)
            med[m] = float(np.median(values.sum(0)))
        for m in NAMES:
            best = min((med[v], v) for v in NAMES if v != m)
            rows.append(
                dict(
                    domain=dom,
                    kind=kind,
                    method=m,
                    cases=len(part),
                    comparisons=totals("comparisons"),
                    prefix=totals(m),
                    rounds=rounds,
                    ms=med[m],
                    competitor=best[1],
                    ratio=best[0] / med[m],
                    wins=int((durations[m] == np.min(list(durations.values()), axis=0)).sum()),
                )
            )
    return rows


def main(args):
    check_seals("SPLICE-CODE", "DISTINCTION-SIGNALS", "DISTINCTION-DATA")
    if args == ["run"]:
        cases = list(from_shelf()) + [stress(m, k) for k, m in product(STRESS, LENGTHS)]
        ensure(len(cases) == 39)
        a, b = collect(cases)
        write("splice_cases", a)
        write("splice_times", b)
        write("splice_summary", describe(a, b))
    else:
        ensure(not args)
        check_seals("SPLICE-RESULTS")
    a = records("splice_cases")
    b = records("splice_times")
    prior = {"b" + row["book"]: row for row in records("distinction_margins")}
    ensure(
        len(a) == 39
        and len(prior) == 24
        and sum(v["domain"] == "chapters" for v in a) == len(prior)
    )
    for t in a:
        if t["domain"] == "chapters":
            ensure(prior[t["case"]]["label_sha"] == t["label_sha"])
        else:
            case = stress(int(t["reference"]), t["domain"])
            out = case.execute(engines()["join"], "codes")
            base = case.verify(*out)
            compare([t], [dict(**case.detail(), base_sha=base)])
    print("summary", compare(records("splice_summary"), describe(a, b)))


if __name__ == "__main__":
    main(sys.argv[1:])
