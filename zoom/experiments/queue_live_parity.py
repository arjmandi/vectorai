"""Replay each gated purchase and compare against decisions sealed before this test."""

from hashlib import sha256

import numpy as np

from src import rescue_policy
from src.beacon import require
from src.beacon_field import SIZE
from src.conduit_bench import ALL as FIXED_OPTIONS
from src.conduit_policy import MAIN
from src.dividend_policy import PRIMARY as OLD
from src.queue_budget import (
    BEST,
    FIELD,
    FIXED,
    INDEPENDENT,
    SEED,
    Delivery,
    Purchases,
    assignment,
    decide,
    exhaustive,
)
from src.squadshifts_observe import folder
from src.squadshifts_rules import METHODS
from src.trail import verify_trace

from .common import write
from .conduit_data import models as forecast
from .dividend_estimate import models as prior
from .overtake_select import law
from .pledge_fit import schedule
from .reader_replay import records
from .squadshifts_menu import control, settings
from .squadshifts_service import inputs


def prices():
    return dict(
        law=law(),
        prior=prior(),
        selected=schedule(),
        forecast=forecast()["span"],
        independent=rescue_policy.plan(settings("rescue")),
        shares={
            r["method"]: float(r["share"])
            for r in records("conduit_shares")
            if r["panel"] == "pooled"
        },
    )


def main():
    s, v, raw = inputs("design")
    models = prices()
    base = control(s.y, s.words, v.maps, models["law"], models["prior"])
    with np.load(folder("design") / "decision.npz") as f:
        known = dict(f)
    n = len(raw)

    def quote(i, j, full):
        require(np.array_equal(j, v.j[i]), "Unpriced location")
        if full:
            return v.proposal.packet[i], v.proposal.extra[i]
        return v.access("equilibrium")(i, j), None

    rows = []
    for method in (*FIELD, "eight"):
        st = Purchases(n, lambda i, j: raw[i, j])
        if method == "eight":
            a = exhaustive(s.y["prior"], st)
            z = Delivery(a, a.act)
        else:
            z = decide(method, st, base.x.rich, base.x.weak, base.context, quote, models, SEED)
        st.audit(z.physical)
        verify_trace(st.trace, st.mask)
        reference = None
        if method in ("eight", "one", "mixture"):
            mix = assignment(n, models["shares"], SEED)
            target = (
                [FIXED[k] for k in mix]
                if method == "mixture"
                else ["retrieval_8" if method == "eight" else BEST] * n
            )
            code = known["fixed"][np.arange(n), [FIXED_OPTIONS.index(r) for r in target]]
        else:
            k = METHODS.index(INDEPENDENT.get(method, OLD if method == "selective" else MAIN))
            code = known["code"][k]
            reference = known["trace"][k]
            require(np.array_equal(reference, z.choice.act.trace), "Different order")
        require(np.array_equal(code, z.choice.code), "Different answer")
        rows.append(
            dict(
                method=method,
                n=n,
                calls=int(SIZE[st.mask].sum()),
                tokens=int(st.total.sum()),
                rounds=len(st.rounds),
                order_checked=n if reference is not None else 0,
                different=int((code != z.choice.code).sum()),
                action_sha=sha256(z.choice.act.trace.tobytes()).hexdigest(),
                code_sha=sha256(z.choice.code.tobytes()).hexdigest(),
            )
        )
        print(method, rows[-1]["calls"], rows[-1]["different"], flush=True)
    write("queue_live_parity", rows)


if __name__ == "__main__":
    main()
