"""Unmarked cheap replies and legally paid prefixes. No reference answer is used here."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .mango import DECODERS, MODES
from .mango_work import EIGHTHS, EXPONENTS, ORIGINS, PRIMARY, SEED
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals
from .yew import HOME, METHODS

BASE = len(MODES) * len(ORIGINS) * len(DECODERS)
N_FIXED = BASE + len(MODES) * len(ORIGINS) * len(METHODS) * 8
N_ACTIVE = BASE * len(EXPONENTS) * len(EIGHTHS) * 2


def descriptors():
    rows = []
    for mode in MODES:
        for origin in ORIGINS:
            for tag in DECODERS:
                rows.append(("fixed", mode, origin, tag, 0, 0, -1))
    for mode in MODES:
        for origin in ORIGINS:
            for j in range(len(METHODS)):
                for depth in range(1, 9):
                    rows.append(("fixed", mode, origin, "paid", 0, 8 * depth, j))
    check(len(rows) == N_FIXED)
    for mode in MODES:
        for origin in ORIGINS:
            for tag in DECODERS:
                for power in EXPONENTS:
                    for jobs in EIGHTHS:
                        for reader in range(2):
                            rows.append(("adaptive", mode, origin, tag, power, jobs, reader))
    check(len(rows) == N_FIXED + N_ACTIVE and len(set(rows)) == len(rows))
    return rows


DESIGN = descriptors()
PRIMARY_ID = DESIGN.index(("adaptive", *PRIMARY))
REFERENCE = DESIGN.index(("fixed", MODES[0], ORIGINS[0], "paid", 0, 64, 0))


def fixed_address(m, s, r, k):
    return BASE + ((m * len(ORIGINS) + s) * len(METHODS) + r) * 8 + k - 1


def address(m, s, j):
    return (m * len(ORIGINS) + s) * len(DECODERS) + j


def plan(i, work, shuffle=False):
    mode, mn, ort, tag, exp, bill, r = DESIGN[i]
    n = work["order"].shape[2]
    m = MODES.index(mn)
    s = ORIGINS.index(ort)
    if mode == "fixed":
        return np.full(n, i, "i"), np.full(n, bill // 8, "i")
    j = DECODERS.index(tag)
    units = work["costs"][m, s, j, EXPONENTS.index(exp), EIGHTHS.index(bill)].astype("i")
    if shuffle:
        units = np.random.default_rng(SEED).permutation(units)
    check(int(units.sum()) == n * bill // 8)
    return np.where(units == 0, address(m, s, j), fixed_address(m, s, r, units)), units


def quoted(documents, k, a, b):
    text = documents[k]
    check(0 <= a < b <= len(text))
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    check(a < b)
    return a, b


def offers(d, documents):
    n = len(d["ids"])
    span = d["span"]
    doc = d["ids"]
    start = d["dp"][doc]
    vals = d["choices"][..., :2]
    check(np.array_equal(vals, vals.astype("i")) and (vals[..., 1] - vals[..., 0] <= 30).all())
    a, b = vals.astype("i").transpose(4, 0, 1, 2, 3)
    check((a >= 0).all() and (a < b).all() and (b <= d["lengths"][None, :, :, None]).all())
    left = span[start[None, :, :, None] + a, 0]
    right = span[start[None, :, :, None] + b - 1, 1]
    result = np.stack((left, right), axis=-1)
    check(result.shape == (len(MODES), n, 8, len(DECODERS), 2))
    check(
        np.array_equal(
            result[:, :, :, -1], np.broadcast_to(result[0:1, :, :, -1], result[:, :, :, -1].shape)
        )
    )
    return result


def paid(stage, d):
    check_seals("YEW-" + stage.upper())
    n = len(d["ids"])
    responses = []
    costs = []
    for r, log in enumerate(table("yew_" + stage + "_readers")):
        loc = HOME / stage / f"read{r}.npz"
        check(r == int(log["index"]) and digest(loc) == log["sha256"])
        check(METHODS[r] == (log["method"], float(log["rate"])))
        with np.load(loc) as f:
            raw = f["raw"].reshape(n, 8, 7)
            units = f["cost"][:, 2:4].reshape(n, 8, 2)
        check(np.isfinite(raw).all() and (raw[:, :, 1] > raw[:, :, 0]).all())
        check((units > 0).all() and (units == units.astype("i8")).all())
        check(
            units[:, :, 0].sum() == int(log["token_layers"])
            and units[:, :, 1].sum() == int(log["attention_pairs"])
        )
        responses.append(raw)
        costs.append(units)
    check(len(responses) == len(METHODS))
    return np.array(responses), np.array(costs, dtype="i8")


@dataclass
class Tape:
    # Each entry represents one fixed policy at one depth. For a service with
    # a varying budget we index the authorized row separately for each question.
    ranks: np.ndarray
    positions: np.ndarray
    bill: np.ndarray

    @classmethod
    def make(cls, d, work, cheap, raw, cost):
        n = len(d["ids"])
        ranks = np.full((N_FIXED, n), 255, "u1")
        pos = np.full((N_FIXED, n, 2), -1, "i")
        bill = np.zeros((N_FIXED, n, 2), "i")
        ii = np.arange(n)
        signal = d["prior"][None] + 1.5 * (raw[..., 2].astype(float) - 0.5 * raw[..., 3])
        for m in range(len(MODES)):
            for s in range(len(ORIGINS)):
                order = work["order"][m, s]
                first = order[:, 0]
                check(np.all(np.sort(order, axis=1) == np.arange(8)))
                for j in range(len(DECODERS)):
                    z = address(m, s, j)
                    ranks[z] = first
                    pos[z] = cheap[m, ii, first, j]
                for r in range(len(METHODS)):
                    winner = np.full(n, 8, "i")
                    best = np.full(n, -np.inf)
                    fees = np.zeros((n, 2), "i8")
                    for k in range(1, 9):
                        current = order[:, k - 1]
                        v = signal[r, ii, current]
                        take = (v > best) | ((v == best) & (current < winner))
                        winner = np.where(take, current, winner)
                        best = np.where(take, v, best)
                        fees += cost[r, ii, current]
                        z = fixed_address(m, s, r, k)
                        ranks[z] = winner
                        pos[z] = raw[r, ii, winner, :2]
                        bill[z] = fees
                    check(np.array_equal(winner, signal[r].argmax(1)))
        check((ranks < 8).all() and (pos >= 0).all() and (pos[:, :, 1] > pos[:, :, 0]).all())
        check((bill[BASE:] > 0).all() and not bill[:BASE].any())
        return cls(ranks, pos, bill)

    def verify(self, i, d, work, cheap, raw, cost, shuffle=False):
        z, units = plan(i, work, shuffle)
        _, mode, origin, tag, _, _, reader = DESIGN[i]
        m, s = MODES.index(mode), ORIGINS.index(origin)
        order = work["order"][m, s]
        for j, k in enumerate(units):
            if k:
                ids = order[j, :k]
                row = raw[reader, j, ids]
                value = d["prior"][j, ids].astype("d") + 1.5 * (
                    row[:, 2].astype("d") - 0.5 * row[:, 3]
                )
                w = int(min(ids[value == value.max()]))
                position = raw[reader, j, w, :2]
                expected = cost[reader, j, ids].sum(0)
            else:
                w = order[j, 0]
                position = cheap[m, j, w, DECODERS.index(tag)]
                expected = np.zeros(2, "i")
            check(w == self.ranks[z[j], j] and np.array_equal(self.positions[z[j], j], position))
            check(np.array_equal(self.bill[z[j], j], expected))
