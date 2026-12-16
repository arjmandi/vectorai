"""Restore only pre-query records and the paid bank. Do not open the target side."""

from hashlib import sha256

import numpy as np

from src.beacon import require, validate_paid, visible_only
from src.chime_fit import Observation
from src.crossing import DIRECT, ORDER, PANELS, commit
from src.data import CACHE
from src.fusion import Decision
from src.fusion_grade import controls, receipts
from src.trail_policy import laws
from src.velocity_store import check_seals

from .beacon_select import frozen
from .chime_fit import recover
from .chime_test import rules as clock
from .common import write
from .fusion_test import rules as fusion
from .lantern_fit import recover as previous
from .reader_replay import records
from .reserve_fit import models as balance
from .reserve_select import rules as newer
from .snell_fit import models
from .snell_select import rules

HOME = CACHE / "crossing"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source(panel, kind):
    require(panel in PANELS and kind in ("input", "paid"), "Wrong acquisition side")
    return CACHE / "checks" / f"{panel}-{kind}.npz"


def observe(panel):
    with np.load(source(panel, "input"), allow_pickle=False) as t:
        y = visible_only(t)
        ids = t["ids"]
        order = t["rows"]
    n = PANELS[panel]
    require(
        np.array_equal(np.sort(order), np.arange(n))
        and ids.shape == (n, 8)
        and ids.min() >= 0
        and np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0),
        "Changed input order",
    )
    with np.load(source(panel, "paid"), allow_pickle=False) as t:
        a = t["replies"]
        require(a.shape == (n, 8, 4, 8), "Wrong archive")
        raw = validate_paid(y, a[:, :, -1, :7].astype(float))
    return y, raw, ids, order


def persist(panel, actions, logs):
    path = HOME / (panel + ".npz")
    HOME.mkdir(exist_ok=True, parents=True)
    require(tuple(actions) == ORDER, "Wrong actions")
    np.savez_compressed(
        path,
        **{
            k: np.stack([getattr(actions[q], k) for q in ORDER])
            for k in ("mask", "trace", "billed")
        },
    )
    data = dict(
        panel=panel,
        n=PANELS[panel],
        policies=len(actions),
        input_sha=digest(source(panel, "input")),
        paid_sha=digest(source(panel, "paid")),
        action_sha=digest(path),
    )
    restore(panel, data, logs)
    return data


def restore(panel, data, logs):
    path = HOME / (panel + ".npz")
    require(
        data["panel"] == panel
        and digest(path) == data["action_sha"]
        and data["input_sha"] == digest(source(panel, "input"))
        and data["paid_sha"] == digest(source(panel, "paid")),
        "Changed response or plan",
    )
    table = {}
    with np.load(path, allow_pickle=False) as t:
        require(set(t) == {"mask", "trace", "billed"}, "Unknown observation field")
        bank = dict(t)
    earlier = {t["method"]: t for t in logs if t["panel"] == panel}
    for i, k in enumerate(ORDER):
        act = Decision(**{label: v[i] for label, v in bank.items()})
        values = receipts(panel, k, act, 0.0)
        require(
            all(str(earlier[k][key]) == str(v) for key, v in values.items() if key != "seconds"),
            "Acquisition changed",
        )
        table[k] = act
    return table


def main():
    check_seals(
        "CROSSING-PLAN",
        "CROSSING-SERVICE-CODE",
        "BEACON-FIT",
        "LANTERN-FIT",
        "CHIME-FIT",
        "CHIME-SELECT",
        "CHIME-TEST",
        "FUSION-SELECT",
        "FUSION-TEST",
        "SNELL-FIT",
        "SNELL-SELECT",
        "SNELL-TEST",
        "RESERVE-FIT",
        "RESERVE-SELECT",
        "RESERVE-TEST",
    )
    base = frozen()
    conditional = previous()
    classifier = recover()
    old = (rules(), models())
    new = (newer(), balance())
    planned = {g.family + "_" + tag: g for tag, g in fusion()}
    earlier = clock()
    direct = dict(controls())[DIRECT]
    inventory = []
    rows = []
    for panel in PANELS:
        y, raw, _, _ = observe(panel)
        est = base(y)
        view = Observation(y, laws(est, conditional, y), classifier)
        a, b = commit(panel, y, raw, est, view, planned, earlier, direct, old, new)
        rows.extend(b)
        inventory.append(persist(panel, a, b))
        print(panel, len(a), "orders sealed", flush=True)
        del y, raw, est, view, a
    write("crossing_actions", rows)
    write("crossing_service", inventory)
    for r in records("crossing_service"):
        restore(r["panel"], r, records("crossing_actions"))
    print("verified", len(rows), "receipts")


if __name__ == "__main__":
    main()
