"""Independently read both digit and ordinary plans after all writes are committed."""

import argparse
import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
from angular_bias import angular, inputs
from counter_check import scores
from counter_data import MANIFEST, split
from counter_head import bundle
from counter_pilot import measure
from counter_reader import METHODS
from counter_trial import MODULES, SIDES, names, teacher, trace_case
from counter_write import ARMS
from drop_data import align
from number_bound import certificate, distance
from number_fit import AIMS, RATES, checked, flags, location
from public_worker import worker
from relation_assets import shared
from surface_fit import ROOT
from surface_public import context, embeddings

from common import digest, save_json, verify


def writer_rows(pilot=False, archived=False):
    spec = json.loads(MANIFEST.read_text())["dev"]["rows"]
    receipt = ROOT / ("number-fit-pilot.json" if pilot else "number-fit.json")
    data = json.loads(receipt.read_text())
    verify(MANIFEST, data["manifest"])
    verify(ROOT / "number_fit.py", data["source"])
    count = 1 if pilot else len(spec)
    receipts = data["receipts"]
    rows = {}
    if len(receipts) != len(RATES) * len(SIDES) * count:
        raise ValueError("Incomplete paired writes")
    for i, meta in enumerate(spec[:count]):
        for cap in RATES:
            for side in SIDES:
                path, folder = location(i, cap, side)
                match = receipts[len(rows)]
                if path.name != match["path"]:
                    raise ValueError("Unexpected record order")
                row = json.loads(verify(path, match["sha256"]).read_text())
                checked(row, meta, i, side, cap, None if archived else folder)
                rows[i, cap, side] = row
    return data, rows


def state(raw, source, assets):
    m = assets[0]
    h = context(m, embeddings(m)[raw.ids])
    if hashlib.sha256(h.tobytes()).hexdigest() != source["target"]:
        raise ValueError("State hash changed")
    return h


def record(i, cap, side):
    return ROOT / "number-dev" / f"{i:02}-{cap}-{side}.json"


def question(raw, source, meta, mask, assets, client, *, path_for=location):
    i, side, cap = [source[k] for k in ("i", "side", "cap")]
    receipt, folder = path_for(i, cap, side)
    h = state(raw, source, assets)
    tok = assets[1]
    doc = align(tok, raw)
    prompts = [q["question"] for q in doc.question_rows]
    pos = meta["positions"]
    ref = teacher(doc, h, assets, prompts, pos)
    m, _, p, d, *_ = assets
    _, _, guess0 = angular(inputs(h, m, p, d, False), p, d, 2.0, 0.9, 1.0)
    if hashlib.sha256(guess0.astype("<i4").tobytes()).hexdigest() != source["estimated"]:
        raise ValueError("Inverse estimate changed")
    estimation_error = distance(doc.ids, guess0, mask)
    modes = {}
    for aim, policy in source["modes"].items():
        outcomes = {}
        for name, trial in policy["outcomes"].items():
            buf = verify(folder / aim / name, trial["sha256"]).read_bytes()
            t = clock()
            pred = client.ask(buf, prompts)
            item = measure(doc, tok, h, meta, pred, ref, clock() - t)
            if name in METHODS:
                item["first_edits"] = [int(pred["first"][j] == doc.ids[j]) for j in pos]
                item["projected_digits"] = distance(pred["ids"], pred["first"], mask)
                if distance(pred["first"], guess0, mask) != trial["write"]["digit_mismatch"]:
                    raise ValueError("Read disagreed with the measured digit loss")
            for k, output in (("digits", "ids"), ("first_digits", "first")):
                guess = pred[output]
                if len(guess):
                    item[k] = distance(doc.ids, guess, mask)
            item["miss"] = trace_case(doc, tok, pred["ids"], item["trace"])
            item["sha256"] = trial["sha256"]
            outcomes[name] = item
        modes[aim] = dict(outcomes=outcomes)
    return dict(
        i=i,
        side=side,
        cap=cap,
        source=digest(receipt),
        inverse_errors=estimation_error,
        teacher=ref,
        modes=modes,
        grader_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        grader_peak_mlx=assets[-1].peak(),
    )


def bounds(row, source):
    results = {}
    for mode in (*METHODS, "selector"):
        keys = [mode if mode != "selector" else source["modes"][a]["selected"] for a in AIMS]
        a, b = [row["modes"][name]["outcomes"][k] for name, k in zip(AIMS, keys, strict=True)]
        u, v = [
            source["modes"][name]["outcomes"][k]["write"]["digit_mismatch"]
            for name, k in zip(AIMS, keys, strict=True)
        ]
        results[mode] = certificate(
            u - v,
            row["inverse_errors"],
            a["projected_digits"],
            b["projected_digits"],
            a["first_digits"] - b["first_digits"],
            a["digits"] - b["digits"],
        )
    return results


def validate(row, source, meta, *, path_for=location):
    i, side, cap = [source[k] for k in ("i", "side", "cap")]
    if (row["i"], row["side"], row["cap"]) != (i, side, cap):
        raise ValueError("Changed source")
    verify(path_for(i, cap, side)[0], row["source"])
    bounds(row, source)
    ref = row["teacher"]
    n = len(meta["positions"])
    old = (
        json.loads(names("dev", 0, 768)[0].read_text())["sides"][side]
        if path_for is location and i == 0 and cap == 768
        else None
    )
    scores(ref, ref, meta["n"], meta["queries"], n)
    for aim in AIMS:
        items = row["modes"][aim]["outcomes"]
        if set(items) != set(ARMS):
            raise ValueError("Incomplete reader set")
        for mode, item in items.items():
            spec = source["modes"][aim]["outcomes"][mode]
            plan = spec["write"]
            if spec["sha256"] != item["sha256"] or not np.isclose(
                item["sse"], plan["sse"], rtol=1e-6, atol=1e-7
            ):
                raise ValueError("Read disagreed with fit")
            scores(item, ref, meta["n"], meta["queries"], n)
            if mode in METHODS and (
                item["calls"] != plan["calls"] or len(item["first_edits"]) != n
            ):
                raise ValueError("Invalid call or edit count")
            if aim == "base" and old and item["trace"] != old["outcomes"][mode]["trace"]:
                raise ValueError("Original scored pilot changed")
            base = row["modes"]["base"]["outcomes"][mode]
            if item["sha256"] == base["sha256"]:
                for k in ("trace", "edits", "digits", "sse", "top1"):
                    if item[k] != base[k]:
                        raise ValueError("Identical record yielded different responses")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    start = clock()
    data, sources = writer_rows(args.pilot)
    assets = bundle(shared())
    docs, spec = split(assets[1])
    mask = flags(assets[1])
    if hashlib.sha256(mask.tobytes()).hexdigest() != data["flag_hash"]:
        raise ValueError("Public digit table changed")
    proofs = []
    with worker(MODULES, "counter_reader") as c:
        for (i, cap, side), row in sources.items():
            raw = docs["dev"][i][SIDES.index(side)]
            source = spec["dev"]["rows"][i]
            path = record(i, cap, side)
            if path.exists():
                result = json.loads(path.read_text())
                validate(result, row, source)
            else:
                result = question(raw, row, source, mask, assets, c)
                validate(result, row, source)
                path.parent.mkdir(parents=True, exist_ok=True)
                part = path.with_suffix(".json.part")
                save_json(part, result)
                part.replace(path)
            proofs.append(dict(name=path.name, sha256=digest(path)))
            print(len(proofs), len(sources), i, cap, side, round(clock() - start, 1), flush=True)
    save_json(
        ROOT / ("number-read-pilot.json" if args.pilot else "number-read.json"),
        dict(rows=proofs, elapsed_s=clock() - start, packets=len(proofs) * len(ARMS) * len(AIMS)),
    )


if __name__ == "__main__":
    main()
