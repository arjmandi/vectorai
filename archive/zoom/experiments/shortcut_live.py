"""Late full-model repairs. Invoice each pass, even when two passes cover the same input."""

import json
import sys
from dataclasses import asdict

import mlx.core as mx
import numpy as np
import pandas as pd

from src.aperture import Head
from src.data import CACHE, OUT, RESULTS, squad
from src.focus_service import serve
from src.lens import Reader
from src.lens import write as encode
from src.net import Net
from src.repair_cost import Gate
from src.shortcut_device import Account, student
from src.slim import Slim

from . import focus_live as live
from . import focus_times as times
from .common import write
from .lens_live import sync
from .live import population
from .shortcut_choose import SELECT
from .shortcut_plan import DIR
from .shortcut_repair import POLICY

FROZEN = OUT / "shortcut-live.json"
SMALL = ("electra", "mr6", "tiny4")


def edition():
    raw = live.options()
    cases = {k: raw[k] for k in live.LEGACY}
    controls = ("single_", "scan_overall_primary_", "rescan_adaptive_primary_")
    for cap in (96, 112, 128):
        for label in controls:
            k = label + str(cap)
            cases[k] = raw[k]
    for k in ("inside_primary_all_128", "cut_primary_128", "scan_inside_112", "rescan_inside_112"):
        cases[k] = raw[k]
    selection = json.loads(SELECT.read_bytes())
    short = selection["chosen"]["primary"]["name"]
    plain = short.rsplit("_", 1)[0] + "_plain"

    def add(label, base, model, gate=None):
        rule = Gate(**gate) if gate else Gate("never")
        cases[label] = dict(raw[base], compact=dict(model=model, gate=asdict(rule)))

    for k in [v["name"] for v in selection["rows"]] + list(SMALL):
        add(k, "single_128", k)
    repaired = json.loads(POLICY.read_bytes())
    for base in controls:
        for cap in (96, 112, 128):
            name = base + str(cap)
            for k in (short, plain):
                add(name + "_" + k, name, k)
            for role, info in repaired.items():
                add(
                    "repair_" + role + "_" + name,
                    name,
                    info["model"],
                    {k: v for k, v in info.items() if k != "model"},
                )
    return live.deduplicate(cases)


def cost(cfg):
    value = live.charge(cfg)
    if "compact" in cfg:
        key = cfg["compact"]["model"]
        if key in SMALL:
            return value + (CACHE / "slim" / key / "converted.safetensors").stat().st_size
        return value + (DIR / (key + ".safetensors")).stat().st_size
    return value


def instantiate(readers, plan):
    models = live.learned_models()
    bank = {}
    bills = []
    out = {}
    for name, cfg in plan.items():
        reader = readers[cfg["kind"]][0]
        service = live.create(reader, models, cfg)
        if "compact" in cfg:
            spec = cfg["compact"]
            key = spec["model"]
            if key not in bank:
                a = sync()
                if key in SMALL:
                    bank[key] = Slim(key, reader.model.dtype)
                else:
                    depth = int(key.split("_")[1])
                    bank[key] = student(reader.model, DIR / (key + ".safetensors"), depth)
                bills.append(
                    dict(
                        model=key,
                        seconds=sync() - a,
                        layers=bank[key].layers,
                        size=bank[key].cfg["hidden_size"],
                        bytes=cost(cfg) - live.charge(cfg),
                    )
                )
            service = Account(service, bank[key], Gate(**spec["gate"]))
        out[name] = service
    return out, bills


def setup(name, data, plan):
    readers = live.queue_live.prepare(name, data.docs, plan)
    a = sync()
    menu, bills = instantiate(readers, plan)
    elapsed = sync() - a
    write(name + "_models", bills)
    return menu, elapsed


def smoke(plan):
    mx.set_default_device(mx.cpu)
    source = squad("check")
    indices = population(source)[:7]
    questions = [source.queries[j] for j in indices]
    docids = list(dict.fromkeys(source.labels[indices].tolist() + list(range(15))))
    docs = [source.docs[i] for i in docids]
    encoder, network = Net("bge", mx.float32), Net("reader", mx.float32)
    head = Head("main", mx.float32)
    where = CACHE / "shortcut_sample"
    encode(where, encoder, head, docs, 8)
    reader = Reader(
        where, encoder, network, head, json.loads((OUT / "pointer_main.json").read_bytes())
    )
    menu, _ = instantiate({k: (reader, None) for k in ("single", "direct")}, plan)
    rows = []
    for key, v in menu.items():
        y, r = serve(v, questions, sync)
        for t in y:
            assert t.answer and t.answer == docs[t.passage][t.left : t.right]
        if "compact" in plan[key]:
            assert (
                r["tokens"] == r["student_tokens"]
                and r["all_tokens"] == r["tokens"] + r["new_tokens"]
            )
            assert r["all_passes"] == r["reads"] + r["new_pairs"]
        rows.append(dict(method=key, tokens=r["tokens"], repairs=r.get("new_tokens", 0), n=len(y)))
    write("shortcut_smoke", rows)
    print("verified", len(rows), flush=True)


def summarize(name):
    times.summarize(name)
    frame = pd.read_csv(RESULTS / (name + "_events.csv"))
    rows = []
    for k, x in frame.groupby("method", sort=False):
        if not x.student_pairs.notna().any():
            continue
        assert np.array_equal(x.student_tokens, x.tokens)
        assert np.array_equal(x.student_pairs, x.reads)
        assert np.array_equal(x.all_passes, x.student_pairs + x.new_pairs)
        assert np.array_equal(x.all_tokens, x.student_tokens + x.new_tokens)
        n = x.n.sum()
        rows.append(
            dict(
                method=k,
                n=n,
                **{
                    j: x[j].sum() / n
                    for j in (
                        "student_pairs",
                        "new_pairs",
                        "all_passes",
                        "student_tokens",
                        "new_tokens",
                        "all_tokens",
                        "new_padded",
                        "padded",
                    )
                },
                fraction=x.new_pairs.sum() / max(1, x.student_pairs.sum()),
            )
        )
    write(name + "_reruns", rows)


if __name__ == "__main__":
    for phase in sys.argv[1:]:
        if phase == "plan":
            book = edition()
            FROZEN.write_text(json.dumps(book, indent=2) + "\n")
            print("methods", len(book["methods"]), "aliases", len(book["aliases"]), flush=True)
        elif phase == "smoke":
            smoke(json.loads(FROZEN.read_bytes())["methods"])
        elif phase in ("pilot", "test"):
            name = "shortcut_live_" + phase
            live.run(
                json.loads(FROZEN.read_bytes())["methods"], name, phase, setup=setup, share=cost
            )
            summarize(name)
        elif phase in ("times_pilot", "times_test"):
            summarize("shortcut_live_" + phase[6:])
        else:
            raise ValueError(phase)
