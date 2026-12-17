"""Choose on selector papers and carry immutable choices through the other panels."""

import json
import sys
import time
from itertools import product

import numpy as np

from src.data import OUT, RESULTS
from src.hickory_loss import DISTRIBUTIONS, LOSSES, ROUNDS, features, stack
from src.revision import combine, price
from src.velocity_store import check_seals

from .common import write
from .edit_build import available, labeled
from .edit_scores import predictions
from .edit_select import SETTINGS as OLD
from .edit_select import WEIGHTS, Proposal
from .hickory_fit import digest, read_models
from .ladder_data import NEW, VALID
from .ladder_views import LEVELS
from .subview_data import parts

CHOICE = OUT / "hickory-choice.json"
PLANS = RESULTS / "hickory_plans.npz"
OLD_NAMES = ("direct", "projection", "subview", "control")
BLENDS = (("", 0.0), *((k, m) for k, m in product(OLD_NAMES[:2], (0.25, 0.5, 0.75))))


def grid():
    for law, loss, n, (other, fraction), w in product(
        DISTRIBUTIONS, LOSSES, ROUNDS, BLENDS, range(len(WEIGHTS))
    ):
        yield dict(law=law, loss=loss, rounds=n, other=other, fraction=fraction, weight=w)


def policies(options, macro):
    if len(options) != 945 or len(macro) != len(options) or not np.isfinite(macro).all():
        raise ValueError("Check policy grid")

    def top(**rules):
        valid = (i for i, spec in enumerate(options) if all(spec[k] == v for k, v in rules.items()))
        return options[max(valid, key=lambda i: macro[i])]

    best = top(loss="joint", law="design")
    main = dict(
        primary=best,
        independent=top(loss="independent"),
        regression=top(loss="regression"),
        unrestricted=top(loss="joint"),
        pure=top(loss="joint", law="design", other=""),
    )
    for name in ("independent", "regression"):
        main["same_" + name] = dict(best, loss=name)
    for name in ("uniform", "tilted"):
        main["same_" + name] = dict(best, law=name)
    for loss in LOSSES:
        main["plain_" + loss] = dict(
            law="design", loss=loss, rounds=ROUNDS[-1], other="", fraction=0.0, weight=0
        )
    main["primary_free"] = best
    return main


def choose(paths, bank, spec, free=False):
    key = (spec["law"], spec["loss"], spec["rounds"])
    v = bank[key]
    if spec["other"]:
        v = combine(v, bank[spec["other"]], spec["fraction"])
    return price(paths, v, WEIGHTS[spec["weight"]], free)


def batch(rows, models, needed):
    """Flat feature input in level order, then one score per original node."""
    t = time.perf_counter()
    x = stack([features(r) for r in rows])
    sizes = np.asarray([r.paths.size for r in rows]).T.ravel()
    cut = np.cumsum(sizes)[:-1]
    bank = [{} for _ in rows]
    bill = {"features": time.perf_counter() - t}
    for key in sorted(needed):
        start = time.perf_counter()
        a, b, n = key
        v = models[a, b].predict(x, num_iteration=n, raw_score=True, num_threads=2)
        if not np.isfinite(v).all() or len(v) != sum(sizes):
            raise ArithmeticError("Incomplete forecast")
        chunks = np.split(v, cut)
        for i, out in enumerate(bank):
            out[key] = chunks[i :: len(rows)]
        bill[f"{a}_{b}_{n}"] = time.perf_counter() - start
    return bank, bill


def offers(part, models, options, dev):
    if dev:
        if part not in VALID:
            raise ValueError("Invalid selector group")
        rows, y = zip(*labeled([part]), strict=True)
    else:
        if part in VALID:
            raise ValueError("Evaluation group only")
        rows = list(available([part]))
        y = [None] * len(rows)
    needed = {(r["law"], r["loss"], r["rounds"]) for r in options}
    bank, bill = batch(rows, models, needed)
    fixed = json.loads(OLD.read_bytes())
    for i, (row, (ident, f)) in enumerate(zip(rows, predictions(part), strict=True)):
        if row.identifier != ident:
            raise ValueError("Forecast order changed")
        earlier = Proposal.from_scores(row, f)
        for k in OLD_NAMES[:2]:
            bank[i][k] = earlier.estimate(fixed[k])
    return rows, y, bank, bill


def select():
    models = read_models()
    options = list(grid())
    table = np.zeros((len(options), 3))
    n = 0
    for part in VALID:
        records, y, forecasts, _ = offers(part, models, options, True)
        for row, truth, bank in zip(records, y, forecasts, strict=True):
            for i, spec in enumerate(options):
                path = choose(row.paths, bank, spec)
                table[i] += [g[k] for g, k in zip(truth, path, strict=True)]
            n += 1
        print(part, n, flush=True)
    if n != 384:
        raise ArithmeticError("Changed selector set")
    table /= n
    scores = table.mean(1)
    choices = policies(options, scores)
    records = [
        dict(index=i, **spec, macro=v, **dict(zip(LEVELS, x, strict=True)))
        for i, (spec, v, x) in enumerate(zip(options, scores, table, strict=True))
    ]
    for k, spec in choices.items():
        print(k, records[options.index(spec)], flush=True)
    write("hickory_selection", records)
    receipt = dict(
        methods=choices,
        fit=digest(RESULTS / "hickory_fit.csv"),
        prior=digest(OLD),
        selection=digest(RESULTS / "hickory_selection.csv"),
    )
    text = json.dumps(receipt, indent=2) + "\n"
    if CHOICE.exists() and CHOICE.read_text() != text:
        raise ArithmeticError("A different choice is already frozen")
    CHOICE.write_text(text)


def older():
    result = {}
    for group in ("older", "remaining"):
        with np.load(RESULTS / f"subview_decisions_{group}.npz") as f:
            names = f["method"].tolist()
            for p, i, ident, x in zip(f["part"], f["index"], f["names"], f["paths"], strict=True):
                key = (str(p), int(i), str(ident))
                if key in result:
                    raise ValueError("Repeated paper")
                result[key] = {k: tuple(int(j) for j in x[names.index(k)]) for k in OLD_NAMES}
    if len(result) != 2139:
        raise ValueError("Check evaluation papers")
    return result


def serve(verify):
    check_seals("HICKORY-SELECTION", "SUBVIEW_older", "SUBVIEW_remaining")
    rule = json.loads(CHOICE.read_text())
    if (
        rule["prior"] != digest(OLD)
        or rule["fit"] != digest(RESULTS / "hickory_fit.csv")
        or rule["selection"] != digest(RESULTS / "hickory_selection.csv")
    ):
        raise ArithmeticError("Choice inputs changed")
    methods = rule["methods"]
    models = read_models()
    previous = older()
    plans = []
    log = []
    reports = []
    for p in [*NEW, *parts()]:
        rows, _, all_scores, bill = offers(p, models, methods.values(), False)
        start = time.perf_counter()
        for row, bank in zip(rows, all_scores, strict=True):
            key = (p, row.i, row.identifier)
            past = previous.pop(key)
            forecast = {
                k: choose(row.paths, bank, v, k == "primary_free") for k, v in methods.items()
            }
            out = {**forecast, **past}
            for k, (a, b, c) in out.items():
                if k != "primary_free" and not (row.paths.left[a, b] and row.paths.right[b, c]):
                    raise ArithmeticError("Non-nested display")
            plans.append(list(out.values()))
            log.append(key)
        reports.append(
            dict(
                part=p,
                papers=len(rows),
                vertices=sum(sum(r.paths.size) for r in rows),
                paths=sum(r.paths.count for r in rows),
                choose=time.perf_counter() - start,
                **bill,
            )
        )
        print(p, len(log), flush=True)
    part, index, names = zip(*log, strict=True)
    if previous or len(set(names)) != len(names) or len(log) != 2139:
        raise ArithmeticError("Incomplete or repeated choices")
    expected = dict(
        choice=digest(CHOICE),
        methods=[*methods, *OLD_NAMES],
        part=part,
        index=index,
        id=names,
        paths=np.array(plans, dtype="i"),
    )
    if verify or PLANS.exists():
        with np.load(PLANS) as f:
            if set(f.files) != set(expected) or any(
                not np.array_equal(f[k], v) for k, v in expected.items()
            ):
                raise ArithmeticError("Different selections on replay")
    else:
        np.savez_compressed(PLANS, **expected)
        write("hickory_service", reports)
    print("verified" if verify else "sealed", len(plans), digest(PLANS), flush=True)


def run(phase):
    check_seals(
        "HICKORY-FIT-PLAN",
        "EDIT_DECISION",
        "HICKORY-FIT",
        "HICKORY-LOSS",
        "HICKORY-CORE",
        "HICKORY-FIT-CODE",
        "HICKORY-SELECT-CODE",
    )
    if phase == "select":
        select()
    elif phase in ("serve", "verify"):
        serve(phase == "verify")
    else:
        raise ValueError("Unknown phase")


if __name__ == "__main__":
    run(sys.argv[1])
