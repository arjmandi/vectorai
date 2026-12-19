"""Replay each release policy. Open the full trajectories only after the schedules finish."""

import sys
from collections import defaultdict

import numpy as np

from src.beacon import require
from src.beacon_field import SIZE
from src.beacon_record import digest
from src.capacity import Batches, Meter
from src.capacity_audit import Audit, priorities
from src.conduit_policy import MAIN, bids
from src.overtake import strength
from src.release import STUDIES, bound, execute, initial
from src.tilt import weights
from src.velocity_store import check_seals
from src.verdict_policy import PANELS

from .common import write
from .conduit_data import models as forecast
from .conduit_data import observations
from .conduit_service import path
from .dividend_estimate import models, setup
from .nearby_stream import questions
from .overtake_select import law
from .pledge_service import context
from .reader_replay import records


class Receipt(Meter):
    def __init__(self, raw):
        super().__init__(raw)
        self.bills = []

    def __call__(self, i, j):
        reply = super().__call__(i, j)
        self.bills.append(reply[:, 6].copy())
        return reply


def charges(log, bills):
    for row, unpaid in zip(log, bills, strict=True):
        cost = np.sort(unpaid.astype(np.int64))
        require(len(cost) == row["count"] and np.all(cost > 0), "Empty wave")
        start = np.arange(0, len(cost), 32)
        stop = np.minimum(start + 32, len(cost))
        width = 8 * ((cost[stop - 1] + 7) // 8)
        padded = int(((stop - start) * width).sum())
        require(padded >= cost.sum(), "Wrong padding")
        yield dict(
            **row,
            tokens=int(cost.sum()),
            batches=len(start),
            padded=padded,
            squared=int(((stop - start) * width**2).sum()),
        )


def audit_bounds(base, raw, first, checker):
    rows = np.arange(base.n)
    p = checker.path
    w = weights(base.locator, 2, 8)
    bonus = 2 * np.log(w)
    ranks = priorities(first, p.bids, "primary")
    marks = base.prior + 1.5 * strength(raw) + bonus
    paid = np.zeros_like(marks)
    score = np.full_like(marks, -np.inf)
    caps = initial(base, w, first, p.order[:, 0])
    for h in range(8):
        if h:
            j = p.order[:, h - 1]
            score[rows, j] = marks[rows, j]
            prob = base.x.after(rows, j, raw[rows, j])
            paid[rows, j] = (1 - base.p[rows, j]) * prob / (1 - prob)
            caps = bound(base, rows, w, bonus, paid, score, ranks[:, h], p.order[:, h])
        high = caps[:, : 8 - h]
        require(
            np.isneginf(caps[:, 8 - h :]).all()
            and (ranks[:, h:] <= high).all()
            and np.array_equal(high[:, 0], ranks[:, h]),
            "An unseen price exceeded its bound",
        )
        yield dict(
            depth=h,
            positions=high.size,
            positive=int((high > 0).sum()),
            tight=int((ranks[:, h:] == high).sum()),
            lower=int((high < ranks[:, h, None]).sum()),
            max_violation=float(np.max(ranks[:, h:] - high)),
        )


def frozen(panel, queries, prior, estimates, fits):
    if panel in PANELS or panel == "check":
        y, raw, _, words, view = context(panel, queries)
        base = setup(panel, words, y, prior, estimates)
        obs = observations(panel, y)
        file = path(panel) if panel != "check" else None
        stem = "conduit"
    else:
        from src.squadshifts_observe import folder

        from .squadshifts_menu import control
        from .squadshifts_service import inputs

        state, view, raw = inputs(panel)
        base = control(state.y, state.words, view.maps, prior, estimates)
        obs = view.proposal
        file = folder(panel) / "decision.npz"
        stem = "squadshifts"
    pointer, price, _, _ = bids(base, view, obs, fits)
    return base, raw, pointer, price["span"], file, stem


def service(panel, inputs, out):
    base, raw, j, first, file, stem = inputs
    payments = {}
    for mode in STUDIES:
        gate = Receipt(raw)
        z = execute(base, gate, j, first, base.n, mode)
        gate.confirm(z.charged)
        payments[mode] = (z, list(charges(z.rounds, gate.bills)))
    checker = Audit(base, raw)
    expected = checker.get(first, "primary", Batches.make(base.n), ["protected"])[1]["protected"]
    out["bounds"].extend(dict(panel=panel, **t) for t in audit_bounds(base, raw, first, checker))
    if file:
        receipt = next(
            r for r in records(stem + "_actions") if r["panel"] == panel and r["method"] == MAIN
        )
        manifest = next(r for r in records(stem + "_service") if r["panel"] == panel)
        require(
            digest(file) == manifest["action_sha" if stem == "conduit" else "sha"]
            and all(
                str(v) == receipt[k]
                for k, v in expected.summary(panel, MAIN, 0).items()
                if k != "seconds"
            ),
            "Original action changed",
        )
        with np.load(file) as h:
            require(
                np.array_equal(h["pointer"], j)
                and np.array_equal(h["price"][0], first)
                and np.array_equal(h["code"][0], expected.code)
                and np.array_equal(h["mask"][0], expected.act.mask)
                and np.array_equal(h["trace"][0], expected.act.trace),
                "Changed final vote",
            )
        old = [
            int(r["count"])
            for r in records(stem + "_rounds")
            if r["panel"] == panel and r["run"] == "span"
        ]
        require(old == [r["count"] for r in payments["length"][1]], "Length-based schedule changed")
    for mode, (z, log) in payments.items():
        a, b = z.early, z.final
        require(
            np.array_equal(b.act.mask, expected.act.mask)
            and np.array_equal(b.act.trace, expected.act.trace)
            and np.array_equal(b.act.billed, expected.act.billed)
            and np.array_equal(b.code, expected.code),
            "Certificate disagrees with sorted chains",
        )
        displaced = int(np.maximum(SIZE[b.act.mask].astype(int) - SIZE[a.act.mask], 0).sum())
        queries = int((a.act.mask != b.act.mask).sum())
        changed = int((a.code != b.code).sum())
        extra = sum(r["count"] for r in log[z.initial :])
        require(
            z.lower <= displaced <= min(z.upper, extra)
            and extra <= z.max_extra
            and changed <= queries <= 2 * displaced
            and (z.lower == 0) == (displaced == 0)
            and (extra == 0) == (displaced == 0),
            "Incorrect uncertainty certificate",
        )
        out["waves"].extend(dict(panel=panel, mode=mode, **t) for t in log)
        early = a.summary(panel, mode, z.serving)
        prefix = log[: z.initial]
        out["schedule"].append(
            dict(
                **early,
                rounds=z.initial,
                largest=max(r["count"] for r in prefix),
                below32=sum(r["count"] for r in prefix if r["count"] < 32),
                batches=sum(r["batches"] for r in prefix),
                padded=sum(r["padded"] for r in prefix),
                squared=sum(r["squared"] for r in prefix),
                lower=z.lower,
                upper=z.upper,
                displaced=displaced,
                different=queries,
                changed=changed,
                certified=int(z.lower == 0),
                max_extra=z.max_extra,
                confirming=z.confirming,
            )
        )
        out["repair"].append(
            dict(
                panel=panel,
                method=mode,
                n=base.n,
                initial=z.initial,
                rounds=len(log),
                extra=extra,
                calls=base.n + extra,
                batches=sum(r["batches"] for r in log),
                tokens=int(z.charged.billed.sum()),
                padded=sum(r["padded"] for r in log),
                discarded=int(z.charged.billed.sum() - b.act.billed.sum()),
                confirming=z.confirming,
                finishing=z.finishing,
                total=z.serving + z.confirming + z.finishing,
                **{k: v for k, v in b.summary(panel, mode, 0).items() if k.endswith("_sha")},
            )
        )
    print(
        panel,
        "(rounds, missed, extra)",
        [
            (r["rounds"], r["displaced"], s["extra"])
            for r, s in zip(
                out["schedule"][-len(STUDIES) :], out["repair"][-len(STUDIES) :], strict=True
            )
        ],
        flush=True,
    )


def main(mode):
    check_seals("RELEASE-PLAN", "CONDUIT-CODE", "CONDUIT-FIT", "CONDUIT-SERVICE", "CONDUIT-AUDIT")
    if mode != "pilot":
        check_seals("RELEASE-CODE")
    if mode == "shift":
        from src.squadshifts import PANELS as shifts

        check_seals("SQUADSHIFTS-SERVICE", "SQUADSHIFTS-AUDIT")
        panels = shifts
    else:
        panels = tuple(PANELS) if mode == "main" else ("check",)
    params = (questions() if mode == "main" else {}, law(), models(), forecast())
    out = defaultdict(list)
    for panel in panels:
        service(panel, frozen(panel, *params), out)
    if mode != "pilot":
        for key, rows in out.items():
            write(("release_shift_" if mode == "shift" else "release_") + key, rows)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["pilot"], ["shift"]), "Usage: [pilot|shift]")
    main(sys.argv[1] if len(sys.argv) > 1 else "main")
