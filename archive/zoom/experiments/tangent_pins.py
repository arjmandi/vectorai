"""Separate exact, constrained and normalized controls. Never feed their scores into the main selection."""

import json
import sys
import time

import numpy as np

from src.data import ROOT
from src.edge_data import digest
from src.tangent import Regression, Signal, response
from src.tangent_choice import RIDGES
from src.tangent_data import BOOKS, FOLDER, HEADS, SIZES, calibration, load, original, save
from src.tangent_pin import Constrained, normalized, pin
from src.tangent_remove import survey

from .common import write


def paths(book, h):
    folder = FOLDER / "pins"
    folder.mkdir(exist_ok=True)
    return folder / f"{book}-{h:02}.npz", folder / f"{book}-{h:02}.json"


def compare(mem, true, probe):
    delta = [a - b for a, b in zip(response(probe, mem).as_tuple(), true.as_tuple(), strict=True)]
    return dict(zip(("y", "z", "d", "dz"), (float(np.max(np.abs(x))) for x in delta), strict=True))


def compute(book, h):
    path, stat = paths(book, h)
    code = digest(ROOT / "TANGENTS-PINS-CODE.sha256")
    if stat.is_file() and path.is_file():
        record = json.loads(stat.read_text())
        if record["digest"] != digest(path) or record["code"] != code:
            raise ValueError("Unbound stored results")
        return record
    start = time.perf_counter(), time.process_time()
    q = calibration(h, True)
    check = calibration(h, False)
    src = original(book, h)
    truth = response(check, src, 64)
    data = survey(q, src)
    s = time.perf_counter()
    probe = q[:32]
    target = Signal(*(x[:32] for x in data.target.as_tuple()))
    fixed = pin(probe, src)
    construction = time.perf_counter() - s
    choices = {}
    trials = []

    def select(rule, readers):
        group = []
        for penalty, m in readers:
            loss = response(check, m.cast()).loss(truth)
            row = dict(
                book=book,
                head=h,
                rule=rule,
                ridge=penalty,
                score=loss,
                size=len(m.k),
                peak=float(np.max(np.abs(m.v))),
            )
            trials.append(row)
            group.append((loss, f"{penalty:g}", m))
        choices[rule] = min(group, key=lambda x: x[:2])[2]

    def ridge(rule, prior):
        fit = Regression(q, prior, data.target)
        select(rule, [(a, fit.fit(a)) for a in RIDGES])

    select("pins", [(-1, fixed.exact)])
    ridge("pins_free", fixed.prior)
    still = Constrained(fixed, q, data.target)
    constrained = []
    exceptions = 0
    for a in RIDGES:
        m, bad = still.fit(a)
        constrained.append((a, m))
        exceptions += int(bad)
    select("pins_fixed", constrained)
    pairs = []
    for rule in ("pins", "pins_fixed", "pins_free"):
        m = choices[rule]
        for kind, reader in (("construction", m), ("stored", m.cast())):
            pairs.append(
                dict(book=book, head=h, rule=rule, precision=kind, **compare(reader, target, probe))
            )
    second = time.perf_counter()
    for t, prior in normalized(data, src, SIZES).items():
        ridge(f"positive{t}", prior)
    third = time.perf_counter()
    save(path, choices)
    rows = load(path)
    if set(rows) != set(choices) or any(m.k.shape != rows[k].k.shape for k, m in choices.items()):
        raise ArithmeticError("Unexpected reader file")
    summary = dict(
        book=book,
        head=h,
        solver=fixed.solver,
        rank=len(fixed.mat),
        positions=len(fixed.indices),
        condition=fixed.condition,
        mass_residual=fixed.mass_error,
        value_residual=fixed.value_error,
        unstable=exceptions,
        source_peak=float(np.abs(src.v).max()),
        fit_seconds=s - start[0],
        exact_seconds=construction,
        pin_seconds=second - s,
        positive_seconds=third - second,
        seconds=time.perf_counter() - start[0],
        cpu=time.process_time() - start[1],
        code=code,
        digest=digest(path),
    )
    print(
        "ready", book, h, summary["positions"], round(summary["seconds"], 3), exceptions, flush=True
    )
    record = {**summary, "pairs": pairs, "trials": trials}
    temp = stat.with_suffix(".stage.json")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temp.replace(stat)
    return record


def main():
    if sys.argv[1:] == ["pilot"]:
        compute("alice", 0)
        return
    if sys.argv[1:] != ["all"]:
        raise ValueError("Specify pilot or all")
    stats, pairs, losses = [], [], []
    for b in BOOKS:
        for h in range(HEADS):
            record = compute(b, h)
            pairs.extend(record.pop("pairs"))
            losses.extend(record.pop("trials"))
            stats.append(record)
    write("tangent_pins", stats)
    write("tangent_pins_precision", pairs)
    write("tangent_pins_candidates", losses)


if __name__ == "__main__":
    main()
