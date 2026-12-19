"""Time the preview policies with the real question, document and span pathways."""

import argparse
import json
import resource

import mlx.core as mx
import numpy as np
from catboost import CatBoostRegressor

from src.aperture import Head
from src.data import CACHE, OUT, RESULTS, squad
from src.lens import Reader
from src.lens import write as encode
from src.net import Net
from src.preview import Panel
from src.slim import Slim

from .common import score, write
from .lens_live import point, summarize, sync
from .live import population
from .selective_read import formula

PRIOR = ("fixed8", "direct_0.015", "mixed_0.015", "prior_0.0", "fixed1r")
TRIALS = (
    "all_adaptive_0",
    "all_adaptive_0.01",
    "all_confidence_0",
    "all_confidence_0.01",
    "all_direct_0",
    "all_direct_0.01",
    "all_static_0",
    "all_certificate_0",
)
CONSTANT = ("direct_1", "direct_2", "location_1", "location_2", "location_4")
STAGES = ("retrieval", "pointer", "preview", "decision", "verification", "format")


def plans():
    old = json.loads((OUT / "lens.json").read_bytes())
    policy = json.loads((OUT / "preview.json").read_bytes())
    gate = json.loads((OUT / "slim_electra.json").read_bytes())
    config = {k: old[k] for k in PRIOR}
    config.update({k: policy[k] for k in TRIALS})
    for k in CONSTANT:
        config["compact_" + k] = dict(
            main=dict(model="electra", **gate[k]), decision=dict(kind="rule", rule=0)
        )
    return config


def kind(c):
    if "main" in c:
        return bool(c["main"]["gain"] or c["main"]["k"] == 0)
    return bool(point(c))


def launch(name, docs, cfg, use_cache):
    t0 = sync()
    encoder = Net("bge")
    brain = Net("reader")
    head = Head("main")
    enc_time = sync() - t0
    opts = json.loads((OUT / "pointer_main.json").read_bytes())
    encoder.embed(["warm encoder"])
    brain.batch([("Which word?", "Just one word.")])
    ticks = sync()
    slim = {}
    est = {}
    for c in cfg.values():
        if "main" not in c:
            continue
        model = c["main"]["model"]
        if model != "pointer" and model not in slim:
            slim[model] = Slim(model)
        if c["decision"]["kind"] not in ("rule", "confidence") and c["tag"] not in est:
            est[c["tag"]] = CatBoostRegressor().load_model(str(formula(c["tag"])))
    extra = sync() - ticks
    loaders = {}
    prep = []
    for use in (False, True):
        mode = "pointer" if use else "direct"
        path = CACHE / f"{'lens' if use_cache else name}_index_{mode}"
        layer = head if use else None
        a = sync()
        if use_cache:
            size = sum((path / v).stat().st_size for v in ("index.vzm", "tokens.npz"))
        else:
            size = encode(path, encoder, layer, docs, 8)
        b = sync()
        r = Reader(path, encoder, brain, layer, opts)
        c0 = sync()
        assert docs == list(r.pages)
        loaders[use] = r
        prep.append(
            dict(
                kind=mode,
                docs=len(docs),
                tokens=len(r.docs.token),
                bytes=size,
                write=b - a,
                reload=c0 - b,
                model_load_all=enc_time + extra,
                bits=8 if use else 0,
                reused=int(use_cache),
            )
        )
        print(prep[-1], flush=True)
    write(name + "_setup", prep)
    menus = {}
    records = []
    for k, c in cfg.items():
        use = kind(c)
        r = loaders[use]
        files = [CACHE / "bge" / "model.safetensors", OUT / "prior.cbm"]
        if use:
            files.append(OUT / "aperture-main.safetensors")
        if "main" in c:
            variant = c["main"]["model"]
            tag = c.get("tag")
            menus[k] = Panel(r, slim.get(variant), est.get(tag))
            if variant != "pointer":
                files.append(CACHE / "slim" / variant / "converted.safetensors")
            if c["decision"]["kind"] not in ("confidence", "rule"):
                files.append(formula(tag))
        else:
            menus[k] = r
        if "main" not in c or c["decision"].get("rule", -1) != 0:
            files.append(CACHE / "reader" / "model.safetensors")
        records.append(
            dict(
                method=k,
                kind="pointer" if use else "direct",
                shared_bytes=sum(f.stat().st_size for f in files),
                settings=json.dumps(c),
            )
        )
    write(name + "_plan", records)
    return menus


def request(reader, c, q, batch, profile):
    stage = dict.fromkeys(STAGES, 0.0)
    timer = [sync()]
    rename = dict(retrieve="retrieval", reader="verification", packing="decision", probe="preview")

    def tick(label):
        timer.append(sync())
        stage[rename.get(label, label)] += timer[-1] - timer[-2]

    collect = tick if profile else None
    if isinstance(reader, Panel):
        result, count = reader.process(q, c, batch, collect)
    else:
        result = reader.read(q, c, batch, collect)
        count = np.zeros((len(q), 3), int)
    elapsed = sync() - timer[0]
    return result, count, elapsed, stage


def run(name, split, n, block, batch, profile, methods):
    data = squad(split)
    rows = population(data)
    if n + 16 > len(rows):
        raise ValueError("Insufficient independent warmup questions")
    warm = rows[-16:]
    rows = rows[:n]
    cfg = plans()
    if methods:
        cfg = {k: cfg[k] for k in methods}
    menus = launch(name, data.docs, cfg, False)
    logs = []
    answers = {k: [] for k in cfg}
    for k, c in cfg.items():
        result, _, _, _ = request(menus[k], c, [data.queries[j] for j in warm], batch, False)
        assert len(result) == len(warm)
    rng = np.random.default_rng(9988)
    t0 = sync()
    for start in range(0, n, block):
        use = rows[start : start + block]
        q = [data.queries[j] for j in use]
        for slot, k in enumerate(rng.permutation(list(cfg)).tolist()):
            result, count, secs, stages = request(menus[k], cfg[k], q, batch, profile)
            logs.append(
                dict(
                    method=k,
                    block=start // block,
                    order=slot,
                    n=len(q),
                    seconds=secs,
                    reads=sum(r.visits for r in result),
                    tokens=sum(r.tokens for r in result),
                    small=count[:, 0].sum(),
                    small_tokens=count[:, 1].sum(),
                    **stages,
                )
            )
            for i, r, cost in zip(use, result, count, strict=True):
                assert 0 <= r.left < r.right <= len(data.docs[r.passage])
                assert r.answer == data.docs[r.passage][r.left : r.right]
                em, f1 = score(r.answer, data.refs[i])
                hit = float(data.labels[i] == r.passage)
                answers[k].append(
                    [
                        int(i),
                        int(r.passage),
                        r.left,
                        r.right,
                        em,
                        f1,
                        hit,
                        hit * f1,
                        r.visits,
                        r.tokens,
                        r.rank,
                        int(r.visits == 0),
                        int(r.level == "preview"),
                        *cost,
                    ]
                )
        if start % (4 * block) == 0 or start + block >= n:
            print(
                "live",
                name,
                start + len(q),
                n,
                round(sync() - t0, 2),
                "peak",
                round(mx.get_peak_memory() / 1e6),
                flush=True,
            )
            write(name + "_events", logs)
            np.savez_compressed(
                RESULTS / (name + ".npz"), **{k: np.asarray(v, "d") for k, v in answers.items()}
            )
    write(
        name + "_runtime",
        [
            dict(
                split=split,
                requests=n,
                warmup=len(warm),
                block=block,
                batch=batch,
                profile=profile,
                host=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                gpu=mx.get_peak_memory(),
                elapsed=sync() - t0,
            )
        ],
    )
    report(name, split)


def report(name, split):
    import pandas as pd

    summarize(name, split)
    file = RESULTS / f"{name}.csv"
    a = pd.read_csv(file).rename(columns={"probe": "returned_small"})
    e = pd.read_csv(RESULTS / f"{name}_events.csv").groupby("method").sum(numeric_only=True)
    a["small"] = a.method.map(e.small) / a.n
    a["small_tokens"] = a.method.map(e.small_tokens) / a.n
    plan = pd.read_csv(RESULTS / f"{name}_plan.csv").set_index("method")
    a["shared_bytes"] = a.method.map(plan.shared_bytes)
    a.to_csv(file, index=False)


def smoke(block=4):
    # No timing claim. Mount the earlier index, and reject any malformed decoded span.
    mx.set_default_device(mx.cpu)
    data = squad("test")
    all_plans = plans()
    cfg = {
        k: all_plans[k]
        for k in (
            "all_confidence_0",
            "all_adaptive_0",
            "compact_location_2",
            "direct_0.015",
            "compact_direct_1",
        )
    }
    menus = launch("preview_smoke", data.docs, cfg, True)
    items = [data.queries[j] for j in population(data)[:block]]
    for k, c in cfg.items():
        answers, charges, _, _ = request(menus[k], c, items, block, True)
        for r in answers:
            assert r.answer == data.docs[r.passage][r.left : r.right] and r.answer
        print(k, len(answers), [r.visits for r in answers], charges[:, 0].sum(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="preview_live")
    p.add_argument("--split", default="test", choices=["test", "adv"])
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--methods", nargs="+")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    if a.smoke:
        smoke()
    elif a.report:
        report(a.name, a.split)
    else:
        run(a.name, a.split, a.n, a.block, a.batch, a.profile, a.methods)
