"""Serialize all second-scale and single-scale control records ahead of grading."""

import csv
import hashlib
import json
from time import perf_counter as clock

import numpy as np
import spectral as law
from common import save_json, verify
from innovation_data import HOME, MANIFEST, path
from innovation_fit import inspect, package
from machine import assets, attributes
from phase_fit import OTHERS, encode, ranking

CAP = 2048
OPTIONS = dict(base=(128, 96, 72), modes=(8, 14, 20, 28))
LOCAL = tuple("local_" + family for family in law.FAMILIES)
GLOBAL = tuple("zoom_" + family for family in law.FAMILIES)
ALL = (*LOCAL, *GLOBAL, *OTHERS)


def cases():
    with MANIFEST.open(newline="") as stream:
        return list(csv.DictReader(stream))


def location(key, method):
    return HOME / "records" / f"{key}-{method}.bin"


def log(key):
    return HOME / "logs" / (key + ".json")


def store(case, head, word):
    name = case["input"]
    if log(name).exists():
        for r in json.loads(log(name).read_text()):
            verify(location(name, r["method"]), r["sha256"])
        return
    y = np.load(verify(path(name), case["sha256"]))
    t = clock()
    loss, policy, basis = inspect(y, head, word, CAP, "meaning", OPTIONS)
    chosen = clock()
    fields, _ = attributes.infer(y, head)
    order = ranking(y, fields, word)
    global_time = clock() - chosen
    rows = []
    for method in ALL:
        start = clock()
        if method in LOCAL:
            family = method.split("_")[1]
            data, stats = package(y, basis, family, CAP, "meaning")
            used = (
                32 + stats["global_modes"] * 16 + stats["local_modes"] * 14 + stats["support_bytes"]
            )
            sec = chosen - t
            select = policy
        else:
            data, info = encode(y, method, CAP, order, fields)
            stats = dict(
                global_modes=info.get("modes", 0),
                local_modes=0,
                sites=0,
                support_bytes=0,
                smallest=1.0,
            )
            used = info["used"]
            sec = global_time if method in GLOBAL else 0
            select = ""
        fit = clock() - start
        dest = location(name, method)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        assert len(data) == CAP and used <= CAP and not any(data[used:])
        rows.append(
            dict(
                input=name,
                method=method,
                cap=CAP,
                used=used,
                sha256=hashlib.sha256(data).hexdigest(),
                choice=select,
                estimate=loss if method in LOCAL else "",
                inspection_s=sec,
                fit_s=fit,
                **stats,
            )
        )
    save_json(log(name), rows)
    print("sealed", name, round(clock() - t, 2), flush=True)


if __name__ == "__main__":
    head = np.load(assets.head())
    with np.load(assets.word_head()) as bag:
        word = dict(bag)
    for case in cases():
        store(case, head, word)
