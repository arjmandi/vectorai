"""Causal observation orders. The only route to a reply is the paid read callback."""

import random
from dataclasses import dataclass
from math import lcm

import numpy as np

from .guten import check
from .verbena import CAP, atoms, oracle, paths, scales, solver

FIXED = ("index", "shuffle", "mass", "density", "viable")
ADAPT = ("involved", "contender", "per_token")
OTHER = ("unit", "full")
NAMES = (*FIXED, *ADAPT, *OTHER)
TARGETS = ("policy", "display")
WIN = "contender"
PRICE = ("calls", "inputs", "outputs", "forced", "challenge", "ties")
READERS = ("exact", "uncut", "majority")
SHUFFLE = 713071


@dataclass(frozen=True)
class Menu:
    """Only anonymous prompt identity, word-set compatibility, votes and input lengths."""

    ids: tuple
    edges: tuple
    weights: tuple
    inputs: tuple

    def verify(self):
        n = len(self.inputs)
        check(n >= 1 and min(self.inputs) > 0)
        check(set(j for part in self.ids for j in part) == set(range(n)))
        check(len(self.ids) == len(self.weights) == 3 and len(self.edges) == 2)
        for h, row in enumerate(self.ids):
            check(len(row) == len(self.weights[h]) and min(self.weights[h]) > 0)
            if h < 2:
                e = self.edges[h]
                check(len(e) == len(row) and all(len(r) == len(self.ids[h + 1]) for r in e))
        scales(self.weights)
        return self

    def owners(self):
        orders = [[] for _ in self.inputs]
        for h, row in enumerate(self.ids):
            for i, j in enumerate(row):
                orders[j].append((h, i))
        return tuple(tuple(r) for r in orders)

    def path(self, pick):
        return {v[k] for k, v in zip(pick, self.ids, strict=True)}

    def responses(self, answers):
        return [[answers[j] for j in row] for row in self.ids]


def viable(edges):
    a, b = map(lambda z: np.asarray(z, bool), edges)
    mid = a.any(0) & b.any(1)
    check(mid.any())
    return a[:, mid].any(1), mid, b[mid, :].any(0)


@dataclass(frozen=True)
class Design:
    menu: Menu
    owners: tuple
    mass: tuple
    parts: tuple
    multiplier: tuple
    fixed: dict

    @classmethod
    def make(cls, m, seed=SHUFFLE):
        m.verify()
        owners = m.owners()
        weight = scales(m.weights)
        live = viable(m.edges)
        parts = []
        legal = []
        for row in owners:
            t = [0, 0, 0]
            kept = 0
            for h, i in row:
                w = m.weights[h][i] * weight[h]
                t[h] += w
                if live[h][i]:
                    kept += w
            parts.append(tuple(t))
            legal.append(kept)
        mass = tuple(map(sum, parts))
        ids = tuple(range(len(mass)))
        any_order = list(ids)
        random.Random(seed).shuffle(any_order)
        options = dict(
            index=ids,
            shuffle=tuple(any_order),
            mass=tuple(sorted(ids, key=lambda i: -mass[i])),
            density=tuple(sorted(ids, key=lambda i: -mass[i] / m.inputs[i])),
            viable=tuple(sorted(ids, key=lambda i: (-legal[i], -mass[i]))),
        )
        check(tuple(options) == FIXED)
        return cls(m, owners, mass, tuple(parts), weight, options)

    def ask(self, name, status, seen):
        stop, incumbent, due, rival, _, left = status
        check(not stop)
        if name in FIXED or name == "unit" or any(due):
            items = self.fixed.get(name, self.fixed["mass"])
            return next(i for i in items if i not in seen)
        check(name in ADAPT)
        moving = [h for h in range(3) if incumbent[h] != rival[h] and left[h]]
        check(moving)
        bonus = {}
        if name != "involved":
            for h in moving:
                j = self.menu.ids[h][rival[h]]
                bonus[j] = bonus.get(j, 0) + left[h] * self.multiplier[h]
        rate = name == "per_token"

        def score(i):
            v = bonus.get(i, 0) + sum(self.parts[i][h] for h in moving)
            return v / self.menu.inputs[i] if rate else v

        selected = max((j for j in range(len(self.mass)) if j not in seen), key=score)
        check(score(selected) > 0)
        return selected


@dataclass(frozen=True)
class Record:
    path: tuple
    bought: tuple
    costs: tuple


def decide(design, name, read):
    """No response summaries are shared between the compared information policies."""
    check(name in NAMES)
    m = design.menu
    ballot = solver(m.weights, m.edges)
    history = {}
    code = {}
    total = forced = challenges = ties = 0
    while True:
        if name == "full" and len(history) < len(m.inputs):
            i = len(history)
        else:
            report = ballot.status(name != "unit")
            ok, p, due, _, margin, _ = report
            if ok:
                check(m.path(p) <= history.keys())
                return Record(
                    tuple(p),
                    tuple(history),
                    (
                        len(history),
                        sum(m.inputs[j] for j in history),
                        total,
                        forced,
                        challenges,
                        ties,
                    ),
                )
            forced += int(any(due))
            challenges += int(not any(due))
            if not any(due):
                ties += int(sum(x * y for x, y in zip(margin, design.multiplier, strict=True)) == 0)
            i = design.ask(name, report, history)
        check(i not in history)
        words, n = read(i)
        check(n >= 1)
        total += int(n)
        history[i] = True
        a = atoms(words, code)
        for h, j in design.owners[i]:
            ballot.observe(h, j, a)


def all_replies(m, answers):
    """Independent full Python calculations after all observations have been billed."""
    code = {}
    bag = [atoms(a, code) for a in answers]
    exact = oracle(m.responses(bag), m.weights, m.edges)
    full = [frozenset(atoms(a, code, len(a))) for a in answers]
    freq = [tuple(a) for a in answers]
    denom = lcm(*range(1, 2 * max(map(len, full)) + 1))
    ballots = []
    exact_match = []
    for w, where, mult in zip(m.weights, m.ids, scales(m.weights), strict=True):
        f = []
        v = []
        for i in where:
            a = full[i]
            overlap = popularity = 0
            for j, u in zip(where, w, strict=True):
                b = full[j]
                if a and b:
                    overlap += (2 * denom // (len(a) + len(b))) * len(a & b) * int(u)
                    popularity += int(u) * int(freq[i] == freq[j])
            f.append(mult * overlap)
            v.append(mult * popularity)
        ballots.append(f)
        exact_match.append(v)

    def best(by_level):
        return max(paths(m.edges), key=lambda p: sum(by_level[j][i] for j, i in enumerate(p)))

    uncut = best(ballots)
    if max(map(len, full)) <= CAP:
        check(uncut == exact)
    return (exact, uncut, best(exact_match))


def replay(design, answers, outlen):
    n = len(answers)
    check(n == len(design.mass) == len(outlen))
    records = []
    for name in NAMES:
        calls = []

        def read(i, log=calls):
            log.append(i)
            return answers[i], outlen[i]

        rec = decide(design, name, read)
        check(rec.bought == tuple(calls) and len(set(calls)) == len(calls))
        records.append(rec)
    full = all_replies(design.menu, answers)
    check(all(r.path == full[0] for r in records))
    mass, unit = (records[NAMES.index(k)] for k in ("mass", "unit"))
    check(mass.bought == unit.bought[: len(mass.bought)])
    check(records[-1].costs[0] == n)
    return records, full
