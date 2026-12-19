"""Train only on Wild. Choose among stored records on Glass. No evaluation questions here."""

import hashlib
import json
import sys
from time import perf_counter as clock

import numpy as np
import torch

from src.data import RESULTS, ROOT
from src.matching import (
    SELECTORS,
    SIZES,
    TASKS,
    evaluate,
    prepare,
    select,
    survey,
    teacher,
    variations,
)
from src.matching_release import WORK, check, verify
from src.rays_data import HEADS, VOLUMES, calibrate, original
from src.tangent import Memory
from src.velocity_store import check_seals

from .matching_parity import preset, save
from .rays_fit import verify_sources


def key(data):
    h = hashlib.sha256()
    for name in sorted(data):
        a = data[name]
        h.update(repr((name, a.dtype.str, a.shape)).encode() + b"\n")
        h.update(a.tobytes())
    return h.hexdigest()


def filenames(b, h):
    return [WORK / f"fit_{b}_{h:02d}.{ext}" for ext in ("json", "npz")]


def fingerprint():
    names = ("MATCHING-PLAN", "MATCHING-CORE", "RAYS-INPUTS")
    return hashlib.sha256(
        b"".join((ROOT / (k + ".sha256")).read_bytes() for k in names)
    ).hexdigest()


def ready(b, h):
    meta, path = filenames(b, h)
    content = json.loads(meta.read_text())
    check(content["id"] == fingerprint() and content["book"] == b and content["head"] == h)
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    check(key(data) == content["stamp"])
    chosen = {k: Memory(*(data[k + "_" + tag] for tag in "kbv")) for k in content["selected"]}
    check(all(a.size == 33280 for a in chosen.values()))
    return content, chosen


def losses(q, goal, m):
    pred = evaluate(q, m)
    err = (pred.y - goal.y).reshape(2, -1)
    rel = np.sum(err**2, axis=1) / np.sum(goal.y.reshape(2, -1) ** 2, axis=1)
    mse = np.mean((pred.z - goal.z).reshape(2, -1) ** 2, axis=1)
    values = [*rel, *mse, 0.5 * (rel.sum() + 0.05 * mse.sum())]
    check(np.isfinite(values).all())
    return [float(v) for v in values]


def choice(records):
    """Fixed published settings, a pure offset, and the declared validation searches."""
    menu = {}
    for method in SELECTORS:
        for t in SIZES:
            keys = [k for k in records if k[:2] == (method, t)]
            for schedule in TASKS:
                for variant in ("published", "shift"):
                    k = (method, t, schedule, variant)
                    if k in records:
                        menu["_".join(map(str, k))] = k
            for rule, i in (("tuned", 4), ("first", 0), ("second", 1)):
                menu[f"{method}_{t}_{rule}"] = min(keys, key=lambda k: (records[k][i], k))
    return menu


def compute(b, h):
    start = clock()
    source = original(b, h)
    dev = calibrate(h, False, 512)
    q = np.concatenate([dev, 2 * dev])
    truth = teacher(q, source)
    prepared = clock()
    rows = []
    records = {}
    logs = []
    outputs = {}
    for task in TASKS:
        started = clock()
        data = survey(preset(h, task), source)
        scanned = clock()
        for method in SELECTORS:
            for t in SIZES:
                begin = clock()
                idx = select(data, source, method, t)
                selected = clock()
                check(len(set(idx)) == len(idx) == t)
                invalid = 0
                for variant, mem in variations(data, source, idx, method, 330100 + 100 * b + h):
                    k = (method, t, task, variant)
                    deployed = prepare(mem)
                    vals = [""] * 5
                    if deployed is not None:
                        vals = losses(q, truth, deployed)
                        records[k] = vals
                        outputs[k] = deployed
                    else:
                        invalid += 1
                    rows.append(
                        dict(
                            book=b,
                            head=h,
                            method=method,
                            width=t,
                            schedule=task,
                            variant=variant,
                            valid=int(deployed is not None),
                            max_value=float(np.max(abs(mem.v))),
                            log_zero=float(
                                np.log(np.sum(np.exp(mem.b.astype("d"))) / len(source.k))
                            ),
                            **dict(
                                zip(
                                    ("rel2", "strong2", "mass2", "mass_strong2", "criterion"),
                                    vals,
                                    strict=True,
                                )
                            ),
                        )
                    )
                logs.append(
                    dict(
                        book=b,
                        head=h,
                        method=method,
                        width=t,
                        schedule=task,
                        positions=len(source.k),
                        directions=len(data.q),
                        invalid=invalid,
                        selection=key({"ids": idx.astype("<i8")}),
                        prepare_s=prepared - start if not logs else 0.0,
                        scan_s=scanned - started
                        if method == SELECTORS[0] and t == SIZES[0]
                        else 0.0,
                        selection_s=selected - begin,
                        refits_and_validation_s=clock() - selected,
                    )
                )
    menu = choice(records)
    check(len(rows) == 176)
    data = {name + "_" + tag: getattr(outputs[k], tag) for name, k in menu.items() for tag in "kbv"}
    content = dict(
        id=fingerprint(),
        book=b,
        head=h,
        stamp=key(data),
        rows=rows,
        selected={name: "_".join(map(str, k)) for name, k in menu.items()},
        logs=logs,
    )
    return content, data


def fit(b, h, mode):
    meta, path = filenames(b, h)
    start = clock()
    if not meta.exists() or mode == "verify":
        content, data = compute(b, h)
        if not meta.exists():
            check(mode != "verify")
            tmp = path.with_suffix(".pending")
            with tmp.open("wb") as file:
                np.savez_compressed(file, **data)
            tmp.replace(path)
            tmp.write_text(json.dumps(content, allow_nan=False))
            tmp.replace(meta)
        old, _ = ready(b, h)
        for k in ("id", "rows", "selected", "stamp"):
            check(old[k] == content[k], b, h, k)
        check([r["selection"] for r in old["logs"]] == [r["selection"] for r in content["logs"]])
    content, models = ready(b, h)
    print(
        mode,
        b,
        h,
        len(models),
        sum(x["invalid"] for x in content["logs"]),
        round(clock() - start, 3),
        content["stamp"][:12],
        flush=True,
    )
    return content


def run(mode):
    check(mode in ("pilot", "export", "verify"))
    torch.set_num_threads(1)
    check_seals("MATCHING-PLAN", "MATCHING-CORE", "RAYS-INPUTS")
    verify()
    verify_sources()
    rows = []
    costs = []
    selected = []
    for b in VOLUMES:
        for h in range(HEADS):
            content = fit(b, h, mode)
            if mode == "pilot":
                return
            rows.extend(content["rows"])
            costs.extend(content["logs"])
            for name, winner in content["selected"].items():
                selected.append(
                    dict(book=b, head=h, record=name, choice=winner, sha=content["stamp"])
                )
    check(len(rows) == 8448 and len(costs) == 384)
    save("fit", rows, mode)
    save("winner", selected, mode)
    save("costs", costs, mode)
    if mode == "verify":
        check((RESULTS / "matching_parity.csv").exists())


if __name__ == "__main__":
    run(sys.argv[1])
