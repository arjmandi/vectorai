"""Separate later forecast selection from the original calibration and from evaluation."""

import csv
import sys

import numpy as np

from src.crest import ensure
from src.folio_data import BASE, ROOT, digest
from src.folio_handles import references
from src.folio_score import labels
from src.horizon_store import observed, read
from src.velocity_apply import layer_bill
from src.velocity_fit import DEPTHS, PLANS, offers
from src.velocity_store import check_seals
from src.velocity_window import individual

from .horizon_replay import rows
from .velocity_one import training
from .velocity_select import load_models

LOCAL = BASE / "council"
FOLDER = ROOT / "results"
SHAPES = dict(fit=(59, 98), val=(98, 118), test=(0, 86))
SIZES = dict(fit=39, val=20, test=86)


def path(k):
    return FOLDER / ("council_" + k + ".csv")


def write(k, data):
    ensure(len(data) > 0 and not path(k).exists())
    with path(k).open("w", newline="") as s:
        w = csv.DictWriter(s, fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)
    print(k, len(data), flush=True)


def entries(k):
    with path(k).open() as s:
        return list(csv.DictReader(s))


def local(split):
    ensure(split in SHAPES)
    return LOCAL / (split + ".npz")


def inventory(split):
    return "dev" if split == "test" else "train"


def data(split):
    k = "council_test" if split == "test" else "council_train"
    check_seals(k.upper().replace("_", "-"))
    entry = next(r for r in entries(k.removeprefix("council_")) if r["split"] == split)
    f = local(split)
    ensure(entry["sha"] == digest(f.read_bytes()))
    with np.load(f, allow_pickle=False) as p:
        z = {k: p[k] for k in p.files}
    ensure(z["scores"].shape == (int(entry["n"]), len(DEPTHS), len(PLANS), 4))
    return z


def requests(split):
    x = inventory(split)
    a, b = SHAPES[split]
    refs = references(x)[a:b]
    if split != "test":
        yield from zip(refs, training(a, b), strict=True)
        return
    check_seals("COUNCIL-CHOICE", "HORIZON-PANEL", "HORIZON-RESULTS")
    for ref, expected in zip(refs, rows("inventory"), strict=True):
        doc, arrays, receipt = read(ref)
        ensure({k: str(v) for k, v in receipt.items()} == expected)
        yield ref, observed(doc, arrays, ref.requests()["tails"])


def prepare(split, gates):
    truth = labels(inventory(split))
    segments = []
    for ref, q in requests(split):
        ensure(q.number == ref.article)
        y, h = np.asarray([truth[k] for k in ref.labels()], int).T
        z = []
        for m in PLANS:
            p = individual(q, gates[m])
            check = offers(q, gates[m])
            ensure(np.array_equal(p.selected, check.selected))
            z.append(p.logits)
        segments.append(
            dict(
                scores=np.stack(z, axis=2),
                teacher=q.final.argmax(1),
                human=y,
                hard=h.astype(bool),
                book=np.full(len(y), ref.article, int),
                unit=layer_bill(q),
                length=q.length,
            )
        )
    ensure(len(segments) == SIZES[split])
    fields = {k: np.concatenate([x[k] for x in segments]) for k in segments[0]}
    n = len(fields["human"])
    ensure(fields["scores"].shape == (n, 8, 7, 4))
    return fields


def save(split, z):
    f = local(split)
    ensure(not f.exists())
    np.savez(f, **z)
    hit = z["teacher"] == z["human"]
    return dict(
        split=split,
        books=len(set(z["book"])),
        n=len(hit),
        tokens=z["length"].sum(),
        correct=hit.sum(),
        hard=z["hard"].sum(),
        difficult=(hit & z["hard"]).sum(),
        work=z["unit"].sum(),
        forecasts=z["scores"][..., 0].size,
        sha=digest(f.read_bytes()),
    )


def check(records, sections):
    truth = np.concatenate([x["teacher"] for x in sections])
    human = np.concatenate([x["human"] for x in sections])
    hard = np.concatenate([x["hard"] for x in sections])
    forecast = np.concatenate([x["scores"] for x in sections]).argmax(-1)
    n = len(truth)
    seen = set()
    for r in records:
        i = list(PLANS).index(r["method"])
        j = DEPTHS.index(int(r["stop"]))
        ensure((i, j) not in seen and int(r["n"]) == n)
        seen.add((i, j))
        ensure(int(r["same"]) == (forecast[:, j, i] == truth).sum())
    ensure(len(seen) == 56)
    return [
        dict(
            method=m,
            stop=d,
            n=n,
            same=int((forecast[:, j, i] == truth).sum()),
            correct=int((forecast[:, j, i] == human).sum()),
            hard=int(((forecast[:, j, i] == human) & hard).sum()),
        )
        for i, m in enumerate(PLANS)
        for j, d in enumerate(DEPTHS)
    ]


def main(name):
    check_seals(
        "COUNCIL-PLAN",
        "COUNCIL-INPUTS",
        "VELOCITY-TRAIN",
        "VELOCITY-TRAIN-CODE",
        "VELOCITY-FIT",
        "VELOCITY-FIT-CODE",
        "VELOCITY-LIVE-CODE",
    )
    ensure(name in ("train", "test"))
    LOCAL.mkdir(exist_ok=True, parents=True)
    gates, _ = load_models()
    if name == "test":
        check_seals("COUNCIL-CHOICE", "COUNCIL-FIT", "COUNCIL-TRAIN", "COUNCIL-ANALYSIS")
        sets = ["test"]
        records = list(rows("readouts"))
    else:
        sets = ["fit", "val"]
        with (FOLDER / "velocity_profiles.csv").open() as f:
            records = [r for r in csv.DictReader(f) if r["group"] == "calibrate"]
    sections = [prepare(s, gates) for s in sets]
    checked = check(records, sections)
    if name == "test":
        lookup = {
            (r["method"], int(r["level"])): r
            for r in rows("policy")
            if r["kind"] == "stop" and r["method"] in PLANS
        }
        for z in checked:
            v = lookup[z["method"], z["stop"]]
            ensure(z["correct"] == int(v["correct"]) and z["hard"] == int(v["hard_correct"]))
    write(name + "_check", checked)
    write(name, [save(s, v) for s, v in zip(sets, sections, strict=True)])


if __name__ == "__main__":
    main(sys.argv[1])
