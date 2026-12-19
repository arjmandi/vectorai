"""The planned questions are identical. Each alternative performs its own retrieval and scoring."""

import json
import sys
from dataclasses import asdict

import mlx.core as mx

from src.aperture import Head
from src.contest_device import Check
from src.contest_reader import SEQUENTIAL, Policy
from src.data import CACHE, OUT, squad
from src.focus_service import serve
from src.lens import Reader
from src.lens import write as encode
from src.net import Net

from . import focus_live as live
from . import focus_times
from .common import write
from .contest_eval import CORE, plan
from .contest_fit import GRID, MODEL
from .contest_select import nets
from .lens_live import sync
from .live import population
from .value_read import FOLDER, PICK

FROZEN = OUT / "contest-live.json"


def edition():
    raw = live.options()
    cases = {k: raw[k] for k in live.LEGACY}
    for allowance in (96, 112, 128):
        for prefix in ("single_", "scan_overall_primary_", "rescan_adaptive_primary_"):
            k = prefix + str(allowance)
            cases[k] = raw[k]
    names, settings = plan()
    for cap in (128, 96):
        for label in (*CORE, "compare_next", "compare_batch", "compare_independent", "prior"):
            choice = settings[names[label]]
            if choice.method == "full":
                continue
            cases[f"inspect_{label}_{cap}"] = dict(raw[f"single_{cap}"], inspect=asdict(choice))
    return live.deduplicate(cases)


def cost(cfg):
    files = []
    if "inspect" in cfg:
        p = Policy(**cfg["inspect"])
        if p.teacher:
            files.extend([MODEL, GRID])
        if p.method in SEQUENTIAL:
            step, seed = json.loads(PICK.read_bytes())["chosen"].split("-")
            if seed == "avg":
                raise ValueError("Expected the locked single model")
            files.append(FOLDER / f"reader-{seed}-{step}.npz")
    return live.charge(cfg) + live.sizes(files)


def setup(name, data, plan):
    readers = live.queue_live.prepare(name, data.docs, plan)
    start = sync()
    teacher, reward = nets()
    m = dict(live.learned_models(), teacher=teacher, reward=reward)
    menu = {}
    for key, cfg in plan.items():
        reader = readers[cfg["kind"]][0]
        menu[key] = (Check if "inspect" in cfg else live.create)(reader, m, cfg)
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
    where = CACHE / "contest_sample"
    encode(where, encoder, head, docs, 8)
    reader = Reader(
        where, encoder, network, head, json.loads((OUT / "pointer_main.json").read_bytes())
    )
    teacher, reward = nets()
    m = dict(live.learned_models(), teacher=teacher, reward=reward)
    rows = []
    for key, cfg in plan.items():
        svc = (Check if "inspect" in cfg else live.create)(reader, m, cfg)
        y, r = serve(svc, q, sync)
        for t in y:
            assert t.answer and t.answer == docs[t.passage][t.left : t.right]
        if "inspect" in cfg:
            assert r["tokens"] <= r["permitted"] <= len(q) * cfg["op"]["cap"]
            assert r["reads"] <= r["commissioned"]
        rows.append(
            dict(method=key, bytes=cost(cfg), tokens=r["tokens"], n=len(y), calls=r["reads"])
        )
    write("contest_smoke", rows)
    print("verified", len(rows), flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "plan":
            book = edition()
            FROZEN.write_text(json.dumps(book, indent=2) + "\n")
            print("methods", len(book["methods"]), len(book["aliases"]), flush=True)
        elif job == "smoke":
            smoke(json.loads(FROZEN.read_bytes())["methods"])
        elif job in ("pilot", "test"):
            name = "contest_live_" + job
            live.run(json.loads(FROZEN.read_bytes())["methods"], name, job, setup, cost)
            focus_times.summarize(name)
        else:
            raise ValueError(job)
