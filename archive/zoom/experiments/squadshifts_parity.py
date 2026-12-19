"""Verify every recovered menu column against existing decisions, using no answer key."""

import sys
from hashlib import sha256
from time import perf_counter as clock

import numpy as np

from src import accord, overtake_trial, tilt_trial
from src.beacon import require
from src.beacon_record import digest
from src.conduit_bench import ALL
from src.data import CACHE
from src.dividend_policy import FREE
from src.nearby import Streams, selected
from src.velocity_store import check_seals
from src.verdict_policy import PANELS

from .common import write
from .dividend_estimate import models
from .dividend_service import CURRENT
from .nearby_stream import questions, streams
from .overtake_select import law
from .reader_replay import records
from .scout_select import features
from .squadshifts_menu import control, flatten, menu
from .verdict_service import capture


def previous(panel, n):
    def take(name, suffix=None, field="code", attest="action_sha"):
        row = next(t for t in records(name + "_service") if t["panel"] == panel)
        f = CACHE / name / ((suffix or "{}").format(panel) + ".npz")
        require(digest(f) == row[attest], "Unknown comparison receipt")
        with np.load(f) as a:
            if field == "codes":
                return flatten(a[field][:, :n])
            return a[field][:, :n].T

    def choose(x, names, keys):
        return x[:, [names.index(k) for k in keys]]

    return np.column_stack(
        (
            choose(take("tilt"), tilt_trial.ORDER, tilt_trial.EXPANDED),
            choose(take("overtake"), overtake_trial.ORDER, overtake_trial.FIXED),
            take("yardstick", field="codes", attest="sha"),
            take("scout", "{}-actions", "codes"),
            take("rescue", "{}-actions", "codes"),
            choose(take("dividend", "trace-{}"), CURRENT, FREE),
            choose(take("accord", "actions-{}"), accord.CURRENT, tuple(accord.FIXED)),
            take("capacity", "{}-decisions", "fixed"),
            take("conduit", "{}-decisions")[:, -1, None],
        )
    )


def small(words, n):
    return Streams(
        words.question[: words.qp[n]],
        words.qp[: n + 1],
        words.document,
        words.dp,
        words.addresses[:n],
    )


def check(panel, bank, prior, trees, n):
    t = clock()
    y, raw, _ = capture(panel)
    words = streams(panel, y, bank)
    maps = features(panel, y)
    if n < len(raw):
        y = selected(y, slice(0, n))
        raw = raw[:n]
        words = small(words, n)
        maps = maps[:n]
    base = control(y, words, maps, prior, trees)
    actual, stats = menu(panel, y, raw, words, maps, prior, base)
    stored = previous(panel, n)
    require(actual.shape == stored.shape == (n, len(ALL)), "Wrong layout")
    bad = np.count_nonzero(actual != stored, axis=0)
    if bad.any():
        ids = np.flatnonzero(bad)
        print("wrong", len(ids), bad.sum(), [(ALL[j], int(bad[j])) for j in ids[:10]], flush=True)
    require(
        not bad.any() and sha256(stored.tobytes()).hexdigest() == stats["sha"],
        "Changed fixed menu",
    )
    print(panel, n, actual.size, stats["sha"][:16], round(clock() - t, 3), flush=True)
    return dict(**stats, repeated=actual.size, different=int(bad.sum()), elapsed=clock() - t)


def run(pilot):
    if not pilot:
        check_seals(
            "SQUADSHIFTS-PLAN",
            "SQUADSHIFTS-INPUTS",
            "SQUADSHIFTS-MENU-CODE",
            "CONDUIT-SERVICE",
            "CAPACITY-SERVICE",
            "ACCORD-SERVICE",
            "RESCUE-SERVICE",
            "SCOUT-SERVICE",
            "YARDSTICK-SERVICE",
            "DIVIDEND-SERVICE",
            "OVERTAKE-SERVICE",
            "TILT-SERVICE",
        )
    bank = {} if pilot else questions()
    trees = models()
    prior = law()
    if pilot:
        check("adv", bank, prior, trees, 129)
        return
    write("squadshifts_parity", [check(k, bank, prior, trees, n) for k, n in PANELS.items()])


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["pilot"]), "Usage: [pilot]")
    run(len(sys.argv) == 2)
