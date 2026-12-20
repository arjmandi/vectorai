"""Calibrate numerical accuracy on fixed development packets before reservation."""

import json

import numpy as np
import torch
from cavity_law import infer
from cavity_wire import predict
from hop_choice import RATES, cap
from hop_split import SPLIT
from modifier_wire import read
from relation_law import DEPTH
from string_screen import small
from string_wire import KEYS, SETTINGS, flat, remove
from surface_fit import CACHE, ROOT
from text_constraint import best_path

from common import save_json, verify


def endpoint(q, initial, groups, transitions, n, setting):
    if setting in ("average", "both"):
        h = DEPTH / n
        mass = (1 - h + h**2 / 2 - h**3 / 6 + h**4 / 24) ** n
        q = remove(q, initial, mass)
    if setting in ("valid", "both"):
        index, feasible = best_path(q, groups, transitions)
    else:
        index, feasible = q.argmax(1), None
    return groups[np.arange(len(groups)), index], feasible


def compare(rate, assets):
    _, p, public, bank, transitions = assets
    if rate == "fixed":
        spec, folder = "hop-write.json", "hop-pilot"
    else:
        spec, folder = "hop-lean-write.json", "hop-lean"
    source = json.loads(SPLIT.read_text())["dev"][0]
    meta = json.loads((ROOT / spec).read_text())
    b = verify(CACHE / folder / "field", meta["packets"]["field"]["sha256"]).read_bytes()
    if meta["source"] != source or cap(source["n"], rate) != len(b):
        raise ValueError("Mismatched development item")
    method, _, base = flat(b)
    if method != "field":
        raise ValueError("Wrong method")
    pkt, _ = read(base, p, bank)
    g = p["groups"][pkt["g"]]
    local, _ = predict(KEYS["prior"], pkt, p, public)
    out = {}
    refs = {}
    for n in (32, 16, 8, 4):
        q, info = infer(pkt, p, public, "full", "field", n, policy="omit")
        if n == 32:
            ref = q
        if n == 8:
            prod, _ = predict(KEYS["field"], pkt, p, public)
            if not np.array_equal(prod, q):
                raise ValueError("Changed production law")
        item = dict(
            max_abs=float(np.max(np.abs(q - ref))),
            rms=float(np.sqrt(np.mean((q - ref) ** 2))),
            **info,
        )
        item["changed"] = {}
        item["feasible"] = {}
        for setting in SETTINGS:
            z, valid = endpoint(q, local, g, transitions, n, setting)
            refs.setdefault(setting, z)
            item["changed"][setting] = int((refs[setting] != z).sum())
            item["feasible"][setting] = valid
        out[n] = item
    passed = not any(out[8]["changed"].values()) and out[8]["max_abs"] < 0.001
    return dict(
        rate=rate,
        bytes=len(b),
        source=source["i"],
        sha256=meta["packets"]["field"]["sha256"],
        resolution=out,
        passed=passed,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    assets = small()
    results = [compare(r, assets) for r in RATES]
    save_json(ROOT / "hop-choice-check.json", results)
    print([(a["rate"], a["passed"], a["resolution"][8]["max_abs"]) for a in results])
    if not all(x["passed"] for x in results):
        raise ValueError("Revisit production accuracy before freezing")
