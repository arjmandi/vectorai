"""Train only on fitting books. Reopen every feature and model commitment independently."""

import gc
import json
import sys
from itertools import islice
from time import perf_counter as clock

import numpy as np

from src.guten import check
from src.guten_clauses import inputs as geometry
from src.hazel_measure import contents, inputs
from src.sumac_data import table
from src.sycamore_fit import ALL, BASE, HOME, Panel, hash_arrays, model_file, solve
from src.sycamore_probe import KINDS, Probe, intervals, regions
from src.tulip import digest
from src.tulip_model import intervals as earlier_intervals
from src.tulip_model import regional_example
from src.velocity_store import check_seals

from .common import write
from .guten_enroll import stored, target_file
from .tulip_fit import baseline, catalogue, sources


def stage(name):
    check(name in ("train", "pilot", "val", "test"))
    split = "train" if name == "pilot" else name
    if name == "pilot":
        check_seals("HAZEL-FIRST-COUNTS", "HAZEL-TRAIN-INPUTS")
        saved = table("hazel_first_books")
        hashes = [v["sha"] for v in saved]
    else:
        check_seals(
            "HAZEL-" + split.upper() + "-INPUTS",
            "HAZEL-" + split.upper() + "-READ",
            "HAZEL-" + split.upper() + "-CONTROL",
        )
        saved = table("hazel_" + split + "_read")
        hashes = [v["raw"] for v in saved]
    n = len(saved)
    check(n == dict(pilot=4, train=24, val=16, test=60)[name])
    stream = zip(islice(sources(split), n), inputs(split)[:n], saved, hashes, strict=True)
    for (data, s, _), row, stamp, key in stream:
        m = data[0]
        check(
            m["book"] == row["book"] == stamp["book"]
            and m["split"] == split
            and row["input"] == m["input"]
        )
        original, raw = contents(row, key)
        yield data, s, original, raw, key


def observed(data, s):
    values = s.expose(1)
    reg = regional_example(baseline(data), data[4], values, BASE)
    return reg, values


def local(data, values, geo, a, b):
    rows = catalogue(data, geo, a, b)
    return earlier_intervals(rows, a, b, data[4], values, BASE)


def look(original, raw, mode):
    p = [Probe.read(q, v, mode) for q, v in zip(original, raw, strict=True)]
    check(len(p) == 30)
    return p


def collect(name, mode):
    check(name in ("train", "pilot"))
    panels = []
    sources = []
    start = clock()
    for i, ((data, s, original, raw, sha), rec) in enumerate(
        zip(stage(name), table("guten_learning"), strict=False)
    ):
        m, d, _, _, _, _, shelf, guard, *_ = data
        check(
            m["book"] == rec["book"]
            and m["split"] == "train"
            and digest(target_file(m)) == rec["sha"]
        )
        y = stored(m)
        signals = look(original, raw, mode)
        base, z = observed(data, s)
        reg = regions(base, data, signals)
        active, off, _ = y.events(d, reg.anchor)
        a, b = np.nonzero(active)
        truth = (off + np.floor(reg.anchor).astype("i")[:, :, None])[a, b]
        candidates = local(data, z, geometry(shelf), a, b)
        expanded = intervals(candidates, data, signals, a, b)
        panel = Panel.make(reg, y, d, expanded, truth, guard, a, b)
        sources.append(
            dict(
                book=m["book"],
                raw=sha,
                features=panel.stamp(),
                regional=len(reg.names),
                terms=len(expanded.names),
                intervals=len(panel.spans),
                selected=len(panel.true),
                edges=sum(v.count for v in signals),
                cuts=sum(len(t.cuts) for v in signals for t in v.trace),
            )
        )
        panels.append(panel)
        print(
            "sources",
            name,
            mode,
            i + 1,
            m["book"],
            len(panel.spans),
            round(clock() - start, 2),
            flush=True,
        )
    check(len(panels) == (4 if name == "pilot" else 24))
    sample = Panel.join(panels)
    if name == "train":
        check((len(sample.true), len(sample.spans)) == (548, 150347))
    return sample, sources


class Models:
    def __init__(self, mode, short=False):
        import lightgbm as lgb

        file = model_file(mode, short)
        stem = "sycamore_" + ("pilot" if short else "train") + "_" + mode
        (receipt,) = table(stem + "_fit")
        check(receipt["sha"] == digest(file))
        self.rows = table(stem + "_heads")
        source = json.loads(file.read_bytes())
        check(tuple(source) == ALL == tuple(r["task"] for r in self.rows))
        self.nets = {
            k: (tuple(r["names"]), lgb.Booster(model_str=r["model"])) for k, r in source.items()
        }

    def predict(self, k, features):
        names, net = self.nets[k]
        check(names == features.names and np.isfinite(features.x).all())
        raw = net.predict(features.x.reshape(-1, len(names)), raw_score=True, num_threads=1)
        check(np.isfinite(raw).all())
        return raw.reshape(features.x.shape[:-1])

    def check(self, panel):
        for r in self.rows:
            k = r["task"]
            pred = self.predict(k, panel.inputs(k))
            check(hash_arrays([pred]) == r["prediction"])


def same(stem, rows):
    skip = {"seconds", "elapsed", "total", "preparation"}

    def convert(log):
        return [{k: str(v) for k, v in row.items() if k not in skip} for row in log]

    check(convert(table(stem)) == convert(rows))


def run(name, mode, action):
    check(mode in KINDS and name in ("pilot", "train") and action in ("fit", "repeat", "reopen"))
    check_seals(
        "SYCAMORE-PLAN",
        "SYCAMORE-FIT-PLAN",
        "SYCAMORE-CORE",
        "SYCAMORE-PROBE",
        "SYCAMORE-INPUT",
        "SYCAMORE-MODEL",
        "SYCAMORE-FIT-CODE",
        "GUTEN-LEARNING",
    )
    short = name == "pilot"
    if not short:
        check_seals(*["SYCAMORE-PILOT-" + m.upper() for m in KINDS])
    if action != "fit":
        check_seals("SYCAMORE-" + name.upper() + "-" + mode.upper())
    start = clock()
    panel, records = collect(name, mode)
    gc.collect()
    gap = panel.compatibility()
    data = panel.stamp()
    prep = clock() - start
    key = "sycamore_" + name + "_" + mode
    if action == "fit":
        write(key + "_sources", records)
    same(key + "_sources", records)
    if action != "reopen":
        memo = []
        weights = {}
        for k in ALL:
            weights[k], stat = solve(panel, k, short)
            memo.append(stat)
            print(
                "trained",
                mode,
                k,
                stat["rows"],
                stat["trees"],
                round(stat["loss"], 6),
                round(stat["placement"], 6),
                round(clock() - start, 2),
                flush=True,
            )
            gc.collect()
        HOME.mkdir(exist_ok=True)
        dst = model_file(mode, short)
        value = json.dumps(weights, allow_nan=False).encode()
        if action == "fit":
            if not dst.exists():
                f = dst.with_suffix(".pending")
                f.write_bytes(value)
                f.replace(dst)
            write(key + "_heads", memo)
        check(value == dst.read_bytes())
        info = [
            dict(
                method=mode,
                books=len(records),
                n=len(records) * 30,
                groups=len(panel.true),
                rows=len(panel.spans),
                digest=data,
                models=len(weights),
                zero=gap,
                bytes=dst.stat().st_size,
                sha=digest(dst),
                preparation=prep,
                total=clock() - start,
            )
        ]
        if action == "fit":
            write(key + "_fit", info)
        same(key + "_fit", info)
        same(key + "_heads", memo)
    check(data == table(key + "_fit")[0]["digest"])
    Models(mode, short).check(panel)
    print("verified", name, mode, action, data, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
