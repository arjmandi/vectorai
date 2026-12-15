"""Price the whole service and audit exact passage and character boundaries against both controls."""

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
from src.reopening_reader import Reopen

from . import focus_live as live
from . import focus_times
from .common import write
from .contest_fit import GRID, MODEL, read
from .lens_live import sync
from .live import population
from .reopening import LAW, Plan, chosen
from .reopening_fit import SAVE, model, names

FROZEN = OUT / "reopening-live.json"
ACTIVE = (
    "full",
    "faithful_3",
    "faithful_4",
    "faithful_2",
    "faithful_2.5",
    "faithful_3.5",
    "reference_balanced_3",
    "reference_entry",
    "practical_balanced_3",
    "practical_matching_full",
    "income",
    "response_path",
    "blind_winner",
    "leader",
    "law_winner",
    "rare",
)


def edition():
    raw = live.options()
    cases = {k: raw[k] for k in live.LEGACY}
    for lmt in (96, 112, 128):
        for prefix in ("single_", "scan_overall_primary_", "rescan_adaptive_primary_"):
            key = prefix + str(lmt)
            cases[key] = raw[key]
    labels, settings = chosen()

    def entry(label, p, fixed=False):
        option = asdict(p)
        if p.rule in LAW:
            option.update(axis=LAW[p.rule])
        option.update(fixed=fixed)
        cases["open_" + label] = dict(kind="single", op=dict(cap=384 * p.cap), reopen=option)

    for k in ACTIVE:
        entry(k, settings[labels[k]])
    for cap, method in (
        (3, "blind_winner"),
        (3, "response_winner"),
        (4, "response_mass3"),
        (4, "response_winner"),
    ):
        entry(f"fixed_{method}_{cap}", Plan(method, 0, cap), True)
    return live.deduplicate(cases)


def cost(cfg):
    if "reopen" not in cfg:
        return live.charge(cfg)
    key = cfg["reopen"]["rule"]
    if key in LAW:
        return live.sizes([GRID, MODEL])
    if key in names():
        return (SAVE / (key + ".cbm")).stat().st_size
    return 0


def instantiate(readers, plan):
    m = live.learned_models()
    teacher = read()
    trees = {}
    menu = {}
    for key, cfg in plan.items():
        reader = readers[cfg["kind"]][0]
        if "reopen" not in cfg:
            menu[key] = live.create(reader, m, cfg)
            continue
        name = cfg["reopen"]["rule"]
        if name in names() and name not in trees:
            trees[name] = model(name)
        menu[key] = Reopen(reader, cfg, trees.get(name), teacher if name in LAW else None)
    return menu


def setup(name, data, plan):
    readers = live.queue_live.prepare(name, data.docs, plan)
    start = sync()
    menu = instantiate(readers, plan)
    return menu, sync() - start


def smoke(plan):
    mx.set_default_device(mx.cpu)
    source = squad("check")
    indices = population(source)[:13]
    q = [source.queries[j] for j in indices]
    docids = list(dict.fromkeys(source.labels[indices].tolist() + list(range(15))))
    docs = [source.docs[i] for i in docids]
    encoder, network = Net("bge", mx.float32), Net("reader", mx.float32)
    head = Head("main", mx.float32)
    where = CACHE / "reopening_sample"
    encode(where, encoder, head, docs, 8)
    reader = Reader(
        where, encoder, network, head, json.loads((OUT / "pointer_main.json").read_bytes())
    )
    menu = instantiate({k: (reader, None) for k in ("single", "direct")}, plan)
    rows = []
    for key, svc in menu.items():
        cfg = plan[key]
        if "reopen" not in cfg:
            continue
        y, r = serve(svc, q, sync)
        for t in y:
            assert t.answer and t.answer == docs[t.passage][t.left : t.right]
        assert r["tokens"] <= r["padded"] and r["reads"] == int(len(q) * cfg["reopen"]["cap"])
        rows.append(
            dict(method=key, bytes=cost(cfg), tokens=r["tokens"], n=len(y), calls=r["reads"])
        )
        print(key, r["reads"], flush=True)
    write("reopening_smoke", rows)


def audit(name, plan):
    focus_times.summarize(name)
    events = pd.read_csv(RESULTS / (name + "_events.csv"))
    rows = []
    with np.load(RESULTS / (name + ".npz")) as f:
        for key, cfg in plan.items():
            a = f[key]
            if "reopen" in cfg:
                s = events[events.method == key]
                assert np.array_equal(s.reads, np.floor(s.n * cfg["reopen"]["cap"]))
                assert np.all(s.padded >= s.tokens) and np.all(s.waves <= 2)
            for ref in ("fixed8", "open_full"):
                b = f[ref]
                same = (a[:, 1:4] == b[:, 1:4]).all(1)
                np.testing.assert_array_equal(a[same, 4:8], b[same, 4:8])
                rows.append(
                    dict(
                        method=key,
                        reference=ref,
                        n=len(a),
                        match=same.mean(),
                        changed=(~same).sum(),
                        wrong_source=(a[:, 1] != b[:, 1]).sum(),
                        improved=(a[:, 5] > b[:, 5]).sum(),
                        dropped=(a[:, 5] < b[:, 5]).sum(),
                        coverage=a[:, 6].mean(),
                        f1=a[:, 5].mean(),
                    )
                )
    write(name + "_matches", rows)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "plan":
            book = edition()
            FROZEN.write_text(json.dumps(book, indent=2) + "\n")
            print("methods", len(book["methods"]), len(book["aliases"]), flush=True)
        elif job == "smoke":
            smoke(json.loads(FROZEN.read_bytes())["methods"])
        elif job in ("pilot", "test"):
            selected = json.loads(FROZEN.read_bytes())["methods"]
            name = "reopening_live_" + job
            live.run(selected, name, job, setup, cost)
            audit(name, selected)
        else:
            raise ValueError(job)
