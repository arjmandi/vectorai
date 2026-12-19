"""Assign one expanding set of source spans to all seventeen statements. No labels."""

import sys
from time import perf_counter as clock

import numpy as np

from src.claim_sheet import Topics
from src.clause_data import CACHE, read
from src.sheet_controls import CAPS, direct, expected_sign, price_views

from .clause_calibrate import outfile
from .common import write

ROOT = CACHE / "menu"
TOL = 1.0e-6
MAIN = dict(nodes=2049, tol=TOL, steps=6, per_topic=True, screens=1)
OPTIONS = {
    "joint": (MAIN, "reverse"),
    "joint_off": (MAIN, "reverse"),
    "joint_single": (MAIN, "single"),
    "joint_front": (MAIN, "front"),
    "joint_linear": (dict(MAIN, nodes=1, steps=0, screens=0), "reverse"),
    "joint_tangent": (dict(MAIN, nodes=1, screens=0), "reverse"),
    "joint_low": (dict(MAIN, nodes=21), "reverse"),
    "joint_noforce": (dict(MAIN, nodes=101, screens=0), "reverse"),
}
READERS = ("external", "lexical", "shared")


def predictions(model, phase):
    return ROOT / f"{model}-{phase}.npz"


def choices(book, x, i, rows, log, comparison):
    r = book.rows[i]
    p, q, m, c = x["p"][r], x["q"][r], x["prob"][r], book.words[r]
    w = expected_sign(x["guess"][i], x["mentioned"][i], x["positive"][i])
    start = clock()
    t = Topics(p, q, c)
    built = clock() - start
    masks = {}
    kinds = {}

    def append(k, group, a):
        if k in masks or a.shape != (len(CAPS), len(p)) or a.dtype != bool or (a @ c > CAPS).any():
            raise ArithmeticError("Wrong size or duplicate name")
        if not k.endswith("_single") and np.any(a[:-1] & ~a[1:]):
            raise ArithmeticError("Required words lost")
        masks[k] = a
        kinds[k] = group

    begin = clock()
    for name, val in direct(t, p, q, m, w):
        append(name, "direct", val)
    direct_s = clock() - begin
    start = clock()
    path = []
    proof, extra = price_views(p, q, c, w, steps=512, tol=TOL, log=path)
    flow_s = clock() - start
    for name, val in extra.items():
        append("field_" + name, "field", val)
    g = path[0].copy()
    for s in path:
        if s["step"] in (0, 1, 4, 16, 64, 128, 256, 512) or s == path[-1]:
            if s["maximum"] < g["maximum"]:
                g = s
            log.append(dict(doc=i, n=len(c), last=int(s == path[-1]), **s, best=g["maximum"]))
    start = clock()
    independent = Topics(m, m, c)
    separate_s = clock() - start
    for k, (args, direction) in OPTIONS.items():
        current = independent if k == "joint_off" else t
        display = np.zeros((len(CAPS), len(c)), bool)
        lock = np.zeros(len(c), np.int32)
        for loc in reversed(range(len(CAPS))) if direction == "reverse" else range(len(CAPS)):
            start = clock()
            fit = current.optimize(w, CAPS[loc], lock, **args)
            seconds = clock() - start
            display[loc] = fit.mask
            rows.append(
                dict(
                    doc=i,
                    n=len(c),
                    cap=CAPS[loc],
                    method=k,
                    seconds=seconds,
                    value=fit.value,
                    upper=fit.upper,
                    gap=fit.gap,
                    within=int(fit.gap <= TOL + 1.0e-10),
                    words=int(fit.mask @ c),
                    chosen=fit.mask.sum(),
                    nodes=fit.nodes,
                    paths=fit.paths,
                    steps=fit.steps,
                    screened=fit.exclusions,
                    passes=fit.screens,
                    initial=fit.root,
                    first=fit.linear,
                    tangent=fit.improved,
                )
            )
            if k == "joint":
                # All approximations in this table receive the same preceding locks.
                for code, parameters in (
                    ("primary", None),
                    ("no_upper", dict(MAIN, per_topic=False, nodes=101)),
                    ("squeeze", dict(MAIN, nodes=21)),
                    ("no_screen", dict(MAIN, screens=0, nodes=101)),
                ):
                    alt = (
                        fit
                        if parameters is None
                        else current.optimize(w, CAPS[loc], lock, **parameters)
                    )
                    comparison.append(
                        dict(
                            doc=i,
                            method=code,
                            n=len(c),
                            cap=CAPS[loc],
                            value=alt.value,
                            lower=fit.value - alt.value,
                            upper=fit.upper - alt.value,
                            residual=alt.gap,
                            initial=fit.value - alt.linear,
                            tangent=fit.value - alt.improved,
                            changed=not np.array_equal(fit.mask, alt.mask),
                            equal_reward=abs(alt.value - fit.value) < TOL,
                            hits=alt.nodes,
                            paths=alt.paths,
                        )
                    )
            if direction == "reverse":
                lock = np.where(fit.mask, 0, -1).astype("i")
            if direction == "front":
                lock = fit.mask.astype("i")
        append(k, "joint", display)
    info = dict(
        doc=i,
        n=len(c),
        words=c.sum(),
        rate=w.sum(),
        built=built,
        independent=separate_s,
        direct=direct_s,
        flow=flow_s,
        flow_residual=proof.maximum,
        iteration=proof.step,
        steps=path[-1]["step"],
        cuts=len(proof.rates),
    )
    return list(masks), list(kinds.values()), np.stack(list(masks.values())), info


def run(model, phase):
    if model not in READERS or phase not in ("pilot", "dev", "test"):
        raise ValueError("Check selection split")
    fold = "dev" if phase == "pilot" else phase
    book = read(fold)
    with np.load(outfile(model, fold)) as f:
        x = dict(f)
    ROOT.mkdir(exist_ok=True)
    tag = f"{model}_{phase}"
    rows = []
    cost = []
    pieces = []
    log = []
    comparison = []
    names = kinds = None
    for i in range(3 if phase == "pilot" else len(book)):
        t = clock()
        keys, classes, a, stats = choices(book, x, i, rows, log, comparison)
        if names is not None and (names != keys or kinds != classes):
            raise ArithmeticError("Missing controls")
        names, kinds = keys, classes
        pieces.append(a)
        cost.append(dict(**stats, seconds=clock() - t))
        print(
            model,
            phase,
            i,
            round(cost[-1]["seconds"], 3),
            round(stats["flow_residual"], 10),
            flush=True,
        )
    for k, records in zip(
        ("search", "cost", "mesh", "compare"), (rows, cost, log, comparison), strict=True
    ):
        write(f"sheet_{k}_{tag}", records)
    file = predictions(model, phase)
    offer = file.with_suffix(".writing.npz")
    np.savez_compressed(offer, methods=names, family=kinds, displays=np.concatenate(pieces, axis=2))
    offer.replace(file)
    print("complete", model, phase, len(names), len(pieces), flush=True)


if __name__ == "__main__":
    for key in sys.argv[2:] or READERS:
        run(key, sys.argv[1])
