"""Freeze the three views and numeric changes at every price, without validation references."""

from collections import defaultdict

import numpy as np
from catboost import CatBoostRegressor

from src.edge_data import digest
from src.enumeration_addresses import encode, load, save
from src.graft import METHODS, PREDICT, bids, display, variables
from src.revision_area import LEVELS
from src.revision_inputs import Design
from src.tally_io import identity
from src.vertex_study import verify

from .common import write
from .graft_fit import CLASSES, HOME, LOCK, check, full, purchases, reopen, small, table
from .revision_fit import predict
from .tally_display import replies
from .tally_select import data_for

FILE = HOME / "display.npz"
TRACE = HOME / "trace.npz"


def apply(stage, rows):
    models = [reopen(stage + "_" + k) for k in CLASSES]
    out = predict(models, Design.from_rows(rows), np.ones(len(rows), bool))
    return [out[i] for i in range(len(rows))]


def repeat(rows, bill, estimates, alpha):
    variables1 = variables(rows, bill)
    again = []
    for name in PREDICT:
        path = HOME / f"{name}.cbm"
        (row,) = [x for x in table("models") if x["name"] == name]
        if digest(path) != row["sha256"]:
            raise ArithmeticError("Model changed")
        model = CatBoostRegressor().load_model(str(path))
        again.append(model.predict(variables1, thread_count=1))
    if not np.array_equal(estimates, np.column_stack(again)):
        raise ArithmeticError("Changed estimates")
    with np.load(LOCK) as t:
        for name, values in bids(rows, estimates, alpha).items():
            if not np.array_equal(values, t[name]):
                raise ArithmeticError("Changed priority")


def trace(first, second, ids):
    ptr, span = encode([r.addresses for r in second])
    rows = []
    delta = []
    for a, b in zip(first, second, strict=True):
        e, f = a.exposure, b.exposure
        old = dict(zip(a.names, e.shown, strict=True))
        u = f.shown - np.array([old.get(k, 0) for k in b.names])
        v = f.silence - e.silence
        w = f.charge - e.charge
        s = b.value() - a.value(b)
        d = a.value() - b.value(a)
        if (
            min(s, d) < -1e-10
            or not old.keys() <= b.mapping.keys()
            or abs(u @ b.p + v * b.e - w - s) > 1e-10
            or abs(u @ np.array([a.mapping.get(k, 0) for k in b.names]) + v * a.e - w + d) > 1e-10
        ):
            raise ArithmeticError("Bad exposure identity")
        rows.append((v, w, s, d, e.returned, f.returned))
        delta.extend(u)
    np.savez(TRACE, ptr=ptr, span=span, summary=np.asarray(rows), delta=np.asarray(delta), ids=ids)


def main():
    check()
    verify("TALLY-OBSERVED.sha256")
    verify("GRAFT-DISPLAY-CODE.sha256")
    data = data_for("valid")
    bill, _, alpha, estimates = purchases(data)
    local = small(data, "valid")
    repeat(local, bill, estimates, alpha)
    late = full(data, "valid", local)
    control = apply("small", local)
    post = apply("fused", late)
    ids = identity(data)
    earlier = [r.menu for r in local]
    trace(earlier, post, ids)
    target = replies(data)
    out = defaultdict(list)
    for i, (old, cal, new, mix) in enumerate(zip(earlier, control, post, late, strict=True)):
        decisions = dict(
            small=display(old),
            old={k: old.spans(t) for (k, _), t in zip(LEVELS, (0.675, 0.55, 0.425), strict=True)},
            calibrated=display(cal),
            fused=display(new),
            mean=display(mix.menu),
            switch={
                k: target["count12_" + w][i]
                for (k, _), w in zip(LEVELS, ("strict", "center", "wide"), strict=True)
            },
        )
        if tuple(decisions) != METHODS:
            raise ValueError("Check assignment")
        for method, views in decisions.items():
            if not set(views["short"]) <= set(views["center"]) <= set(views["wide"]):
                raise ArithmeticError("Lost an address")
            for level, pairs in views.items():
                out[method + "_" + level].append(pairs)
    save(FILE, out, ids)
    if load(FILE, ids, len(data)) != out:
        raise ArithmeticError("Changed views on disk")
    write(
        "graft_display",
        [
            dict(
                method=k,
                n=len(data),
                count=sum(map(len, v)),
                sha256=digest(FILE),
                trace=digest(TRACE),
            )
            for k, v in out.items()
        ],
    )
    print("sealed", len(data), len(out), flush=True)


def displays(data):
    verify("GRAFT-DISPLAY.sha256")
    if {(x["sha256"], x["trace"]) for x in table("display")} != {(digest(FILE), digest(TRACE))}:
        raise ArithmeticError("Changed displays")
    return load(FILE, identity(data), len(data))


if __name__ == "__main__":
    main()
