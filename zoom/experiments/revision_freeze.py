"""Freeze local choices and only then reconstruct extra validation predictions."""

import argparse
from csv import DictReader

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor

from src.data import RESULTS
from src.edge_data import digest
from src.enumeration import encode
from src.enumeration_addresses import Surface
from src.referral_ties import digest_order
from src.revision_area import GATES, METHODS, SIMPLE
from src.revision_cache import pack, priorities, restore, save
from src.revision_inputs import features
from src.vertex_study import verify

from .common import write
from .referral_fit import inventory
from .revision_fit import FOLDER, LABELS, NETS, STAGES, assemble, examples, predict, prepare


def reader(name):
    with (RESULTS / "revision_fits.csv").open() as f:
        (row,) = [r for r in DictReader(f) if r["name"] == name]
    path = NETS / f"{name}.cbm"
    if digest(path) != row["sha256"]:
        raise ValueError("Check calibration")
    model = (
        CatBoostRegressor()
        if name in ("priority_value", "priority_signed")
        else CatBoostClassifier()
    )
    model.load_model(str(path))
    return model


def calibrated(stage, design):
    models = [reader(f"{stage}_{s}") for s in LABELS]
    out = predict(models, design, np.ones(len(design.raw), bool))
    return [out[i] for i in range(len(design.raw))]


def decision(rows, menus, key):
    z = np.stack([features(r, m) for r, m in zip(rows, menus, strict=True)])
    values = {}
    for name in GATES:
        m = reader("priority_" + name)
        if name == "change":
            values[name] = m.predict_proba(z, thread_count=1)[:, 1]
        else:
            values[name] = m.predict(z, thread_count=1)
    simple = np.stack([m.signals() for m in menus])
    for j, k in enumerate(SIMPLE):
        values[k] = simple[:, j]
    return values, priorities(values, key)


def required():
    prepare()
    for name in ("REVISION-NETS", "REVISION-FREEZE", "ENUMERATION-ANSWERS"):
        verify(name + ".sha256")


def retrieve(stage, index, surfaces):
    if stage not in STAGES:
        raise ValueError("Unrecognized stage")
    verify(f"REVISION-{stage.upper()}.sha256")
    with (RESULTS / f"revision_{stage}.csv").open() as f:
        (row,) = list(DictReader(f))
    path = FOLDER / (stage + ".npz")
    if row["sha256"] != digest(path):
        raise ValueError("Check frozen stage")
    with np.load(path, allow_pickle=False) as t:
        if index != str(t["index"]):
            raise ValueError("Wrong validation inventory")
        a, b = restore(t, surfaces)
        extra = {}
        if stage == "local":
            extra = dict(
                tokens=t["tokens"],
                priorities={k: t["s_" + k] for k in METHODS},
                orders={k: t[k] for k in METHODS},
            )
    return a, b, extra


def check(primary, index, data):
    if (
        primary["tokens"].shape != (len(data),)
        or primary["tokens"].sum() != 531355
        or min(primary["tokens"]) <= 0
        or inventory(data) != index
    ):
        raise ArithmeticError("Validation input mismatch")
    repeated = priorities(primary["priorities"], digest_order(data))
    if any(not np.array_equal(repeated[k], v) for k, v in primary["orders"].items()):
        raise ArithmeticError("Different decisions")


def run(stage):
    required()
    data = examples("valid")
    index = inventory(data)
    if stage == "full":
        surfaces = [Surface.from_request(r.x) for r in data]
        local, _, meta = retrieve("local", index, surfaces)
        check(meta, index, data)
    rows, design = assemble(data, "valid", stage)
    estimates = calibrated(stage, design)
    block = pack(design.raw, estimates)
    if stage == "local":
        values, orders = decision(rows, estimates, digest_order(data))
        block.update(orders)
        block.update({"s_" + k: v for k, v in values.items()})
        block["tokens"] = np.array([sum(map(len, encode(r.x).pieces)) for r in data], "i")
        check(dict(orders=orders, priorities=values, tokens=block["tokens"]), index, data)
        diagnostics = [
            dict(
                method=k,
                n=len(v),
                distinct=len(np.unique(v)),
                finite=np.isfinite(v).sum(),
                negative=(v < 0).sum(),
                highest=v.max(),
            )
            for k, v in values.items()
        ]
        write("revision_ranks", diagnostics)
    elif any(
        not a.mapping.keys() <= b.mapping.keys() for a, b in zip(local, estimates, strict=True)
    ):
        raise ArithmeticError("Some old candidates became inaccessible")
    path = FOLDER / (stage + ".npz")
    save(path, index, block)
    summary = dict(
        stage=stage,
        n=len(data),
        names=len(design.examples),
        no_candidate=np.sum(np.diff(design.ptr) == 0),
        empty_width=design.empty.shape[1],
        name_width=design.examples.shape[1],
        bytes=path.stat().st_size,
        sha256=digest(path),
    )
    write("revision_" + stage, [summary])
    print(stage, len(data), summary["names"], summary["sha256"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=STAGES)
    run(p.parse_args().stage)
