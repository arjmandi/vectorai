"""Calibrate dispatch on development inputs and commit choices for unseen collections."""

import argparse
import csv
import json
import time

import numpy as np
from common import CACHE, OUTPUT, digest, save_csv, save_json, verify

from . import assets, criteria, writer
from .attributes import features
from .isolate import worker
from .profiles import FILE, METRICS, NAMES

ROOT = CACHE / "machine"
MANIFEST = OUTPUT / "machine-inputs.csv"
PLAN = OUTPUT / "machine-choices.csv"
SPECS = OUTPUT / "machine-selection.json"
DEV = ROOT / "calibration"
POLICIES = ROOT / "policy"


def cases(split):
    if split not in ("dev", "test"):
        raise ValueError("Invalid half")
    with MANIFEST.open(newline="") as stream:
        entries = [r for r in csv.DictReader(stream) if r["split"] == split]
    assert len(entries) == 135
    for i, r in enumerate(entries):
        name = r["key"]
        assert name == f"{split}-{i:03d}"
        path = verify(ROOT / "inputs" / (name + ".npy"), r["sha256"])
        x = np.load(path, allow_pickle=False)
        yield name, x, int(r["cap"])


def codes():
    return [c.code for f in writer.FAMILIES for c in writer.library(f) if c.rate == 4]


def dependency(code):
    good = [MANIFEST, FILE, assets.head(), assets.word_head(), assets.path(code, "reader")]
    if not code.startswith("tree"):
        good.append(assets.path(code, "writer"))
    return {str(p.name): digest(p) for p in good}


def dev_path(code):
    return DEV / (code + ".npz")


def get(code):
    with np.load(dev_path(code), allow_pickle=False) as dat:
        if json.loads(str(dat["assets"])) != dependency(code):
            raise ValueError("A calibration asset changed")
        return dat["risk"]


def run(code):
    if dev_path(code).exists():
        return get(code)
    start = time.perf_counter()
    head = np.load(assets.head())
    with np.load(assets.word_head()) as bag:
        words = dict(bag)
    refs = dependency(code)
    options = [c for c in writer.library(code.split("-")[0]) if c.code == code]
    assert len(options) == 2
    table = np.empty((135, len(options), len(METRICS)))
    missing = np.zeros((135, 3), int)
    with worker(code) as client:
        for i, (_, h, cap) in enumerate(cases("dev")):
            src = criteria.source(h, head, words)
            missing[i] = [not len(s) for s in (src.links, src.changes, src.recent)]
            for j, c in enumerate(options):
                wire = writer.generate(h, cap, c, NAMES[0])
                read = client.decode(wire)
                table[i, j] = criteria.costs(src, read, c, cap, len(wire))
    assert dependency(code) == refs
    DEV.mkdir(parents=True, exist_ok=True)
    path = dev_path(code)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez(stream, risk=table, assets=json.dumps(refs, sort_keys=True), missing=missing)
    tmp.replace(path)
    print("calibrated", code, round(time.perf_counter() - start, 2), flush=True)
    return get(code)


def matrix(family):
    options = writer.library(family)
    by_code = {c.code: get(c.code) for c in options if c.rate == 4}
    return np.stack([by_code[c.code][:, c.rate - 3] for c in options], axis=1)


def policy_path(family):
    return POLICIES / (family + ".npz")


def policy(family):
    info = json.loads(SPECS.read_text())
    path = verify(policy_path(family), info["policies"][family]["sha256"])
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def choices(family, x, models):
    array = np.empty((len(x), len(NAMES), len(writer.RULES)), dtype=np.int16)
    for i, items in enumerate(x):
        for j, name in enumerate(NAMES):
            for k, rule in enumerate(writer.RULES):
                array[i, j, k] = writer.choose(items, models[family], name, rule)
    return array


def selected():
    spec = json.loads(SPECS.read_text())
    verify(FILE, spec["preferences"])
    verify(MANIFEST, spec["inputs"])
    verify(PLAN, spec["choices"])
    for code, refs in spec["models"].items():
        if refs["dependencies"] != dependency(code):
            raise ValueError("Changed model after selection")
    with PLAN.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(writer.FAMILIES) * 135 * len(NAMES)
    result = {}
    for f in writer.FAMILIES:
        policy(f)
        rows_f = [r for r in rows if r["family"] == f]
        lookup = {c.key: i for i, c in enumerate(writer.library(f))}
        for i, r in enumerate(rows_f):
            assert r["input"] == f"test-{i // len(NAMES):03d}" and r["use"] == NAMES[i % len(NAMES)]
        result[f] = np.array([[lookup[r[k]] for k in writer.RULES] for r in rows_f]).reshape(
            135, len(NAMES), -1
        )
    return result


def seal():
    if SPECS.exists():
        selected()
        print("Verified existing selection", digest(SPECS))
        return
    POLICIES.mkdir(parents=True, exist_ok=True)
    head = np.load(assets.head())
    x = np.stack([features(h, c, head) for _, h, c in cases("dev")])
    stats = {"inputs": digest(MANIFEST), "preferences": digest(FILE), "models": {}, "policies": {}}
    models = {}
    for code in codes():
        with np.load(dev_path(code), allow_pickle=False) as f:
            missing = f["missing"].sum(axis=0).tolist()
        stats["models"][code] = {
            "dependencies": dependency(code),
            "development": digest(dev_path(code)),
            "empty_links_changes_recent": missing,
        }
    for fam in writer.FAMILIES:
        models[fam] = writer.fit(x, matrix(fam))
        path = policy_path(fam)
        np.savez(path, **models[fam])
        stats["policies"][fam] = {"bytes": path.stat().st_size, "sha256": digest(path)}
    test = list(cases("test"))
    htest = np.stack([features(h, c, head) for _, h, c in test])
    rows = []
    for fam in writer.FAMILIES:
        options = writer.library(fam)
        pred = choices(fam, htest, models)
        for i, (name, _, _) in enumerate(test):
            for j, p in enumerate(NAMES):
                decision = {rule: options[pred[i, j, k]].key for k, rule in enumerate(writer.RULES)}
                rows.append(dict(input=name, use=p, family=fam, **decision))
    save_csv(PLAN, rows)
    stats["choices"] = digest(PLAN)
    save_json(SPECS, stats)
    selected()
    print("Sealed", len(rows), "rows", stats["choices"], flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("step", choices=("dev", "seal"))
    q.add_argument("--codes", nargs="+", choices=codes(), default=codes())
    args = q.parse_args()
    if args.step == "dev":
        for name in args.codes:
            run(name)
    else:
        seal()
