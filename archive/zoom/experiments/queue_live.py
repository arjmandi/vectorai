"""Live end-to-end comparison of uncached budgeted transfers to the large reader."""

import argparse
import json
import resource

import mlx.core as mx
import numpy as np
import pandas as pd

from src.aperture import Head
from src.data import CACHE, OUT, RESULTS, squad
from src.fast_field import FastField
from src.lens import Reader
from src.lens import write as encode
from src.net import Net
from src.queue_reader import load_extra, process, write_pair

from .action_fit import axes, model_path
from .common import score, write
from .hard_batch import CHOICE
from .lens_live import point, summarize, sync
from .live import population
from .second_head import SAVED, model_file, which

TRANSFER = (
    "fixed8",
    "only",
    "fixed1r",
    "direct_0.015",
    "mixed_0.015",
    "joint_0.015",
    "direct_0.01",
    "crop_adaptive_0.01",
)
STAGES = ("retrieve", "pointer", "decision", "packing", "probe", "reader", "format")


def plans():
    old = json.loads((OUT / "lens.json").read_bytes())
    cfg = {k: dict(kind="single" if point(old[k]) else "direct", old=old[k]) for k in TRANSFER}
    direct = json.loads(CHOICE.read_text())
    weights = json.loads(SAVED.read_text())
    for tag in ("single", "dflow", "donce", "dlocal"):
        caps = [80, 96, 112, 128] if tag in ("single", "dflow") else [96]
        for cap in caps:
            spec = dict(cap=cap, kind=tag, weight=weights[tag][str(cap)], mode="core")
            cfg[f"{tag}_{cap}"] = spec
            if cap == 96 and tag in ("single", "dflow"):
                cfg[f"{tag}_{cap}_round"] = dict(spec, mode="round")
    for cap in (80, 96, 112, 128):
        cfg[f"confidence_{cap}"] = dict(kind="single", cap=cap, option=direct[str(cap)]["conf"])
    return cfg


def prepare(name, docs, plan):
    start = sync()
    encoder, network = Net("bge"), Net("reader")
    encoder.embed(["warm encoder"])
    network.batch([("Which word?", "Just one word.")])
    first = Head("main")
    shared_init = sync() - start
    shared = sum((CACHE / x / "model.safetensors").stat().st_size for x in ("bge", "reader"))
    shared += (OUT / "prior.cbm").stat().st_size
    pointer = json.loads((OUT / "pointer_main.json").read_text())
    result = {}
    stats = []
    for kind in dict.fromkeys(c["kind"] for c in plan.values()):
        root = CACHE / (name + "_index_" + kind)
        head = None if kind == "direct" else first
        extra = kind not in ("single", "direct")
        before = sync()
        add = FastField(kind) if extra else None
        controller = which(kind) if kind != "direct" else None
        load = sync() - before
        t0 = sync()
        if extra:
            size = write_pair(root, encoder, head, add, docs)
        else:
            size = encode(root, encoder, head, docs, 8)
        t1 = sync()
        reader = Reader(root, encoder, network, head, pointer)
        bank = load_extra(root, reader.docs) if extra else None
        t2 = sync()
        assert docs == list(reader.pages)
        fixed = shared
        tree = 0
        if head:
            fixed += (OUT / "aperture-main.safetensors").stat().st_size
            if extra:
                fixed += (OUT / f"aperture-{kind}.safetensors").stat().st_size
                tree = model_file(kind).stat().st_size + axes("double").stat().st_size
            else:
                tree = model_path("single").stat().st_size + axes("single").stat().st_size
        stats.append(
            dict(
                kind=kind,
                docs=len(docs),
                tokens=len(reader.docs.token),
                bytes=size,
                fixed=fixed,
                policy_bytes=tree,
                write=t1 - t0,
                reload=t2 - t1,
                load_models=shared_init,
                load_secondary=load,
            )
        )
        result[kind] = (reader, controller, add, bank)
        print(kind, size, round(t1 - t0, 3), flush=True)
    write(name + "_setup", stats)
    return result


def serve(bundle, qs, cfg, batch, profile):
    reader, controller, second, bank = bundle
    stage = {k: 0.0 for k in STAGES}
    start = sync()
    times = [start]

    def tick(label):
        times.append(sync())
        stage[label] += times[-1] - times[-2]

    func = tick if profile else None
    if "old" in cfg:
        replies = reader.read(qs, cfg["old"], batch, func)
        padded = -1
    else:
        replies, padded = process(reader, qs, cfg, controller, second, bank, batch, func)
    elapsed = sync() - start
    count = sum(a.tokens for a in replies)
    if "cap" in cfg:
        assert count <= cfg["cap"] * len(qs) and count <= padded
    return replies, dict(
        seconds=elapsed, reads=sum(a.visits for a in replies), tokens=count, padded=padded, **stage
    )


def run(name, split, amount, block, batch, profile, methods):
    source = squad(split)
    rows = population(source)
    if amount + 16 > len(rows):
        raise ValueError("Insufficient independent warmups")
    warm = rows[-16:]
    rows = rows[:amount]
    options = plans()
    plan = {k: options[k] for k in methods} if methods else options
    setup = prepare(name, source.docs, plan)
    write(
        name + "_plan",
        [
            dict(method=k, kind=v["kind"], settings=json.dumps(v, sort_keys=True))
            for k, v in plan.items()
        ],
    )
    for c in plan.values():
        serve(setup[c["kind"]], [source.queries[i] for i in warm], c, batch, False)
    logs = []
    answers = {k: [] for k in plan}
    rng = np.random.default_rng(15268)
    t0 = sync()
    for lo in range(0, amount, block):
        part = rows[lo : lo + block]
        qs = [source.queries[i] for i in part]
        for rank, key in enumerate(rng.permutation(list(plan)).tolist()):
            c = plan[key]
            replies, event = serve(setup[c["kind"]], qs, c, batch, profile)
            logs.append(dict(method=key, block=lo // block, order=rank, n=len(part), **event))
            for i, r in zip(part, replies, strict=True):
                text = source.docs[r.passage][r.left : r.right]
                assert text and r.answer == text
                em, f1 = score(text, source.refs[i])
                hit = float(source.labels[i] == r.passage)
                answers[key].append(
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
                        int(r.level == "pointer" and r.visits == 0),
                        int(r.level == "probe"),
                    ]
                )
        if lo % (4 * block) == 0 or lo + len(part) >= amount:
            print(
                name,
                lo + len(part),
                amount,
                round(sync() - t0, 1),
                mx.get_peak_memory(),
                flush=True,
            )
            write(name + "_events", logs)
    write(
        name + "_runtime",
        [
            dict(
                split=split,
                requests=amount,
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
    np.savez_compressed(
        RESULTS / (name + ".npz"), **{k: np.asarray(v, "d") for k, v in answers.items()}
    )
    report(name, split)


def report(name, split):
    summarize(name, split)
    path = RESULTS / f"{name}.csv"
    a = pd.read_csv(path)
    event = pd.read_csv(RESULTS / f"{name}_events.csv")
    cfg = pd.read_csv(RESULTS / f"{name}_plan.csv")
    plan = {r.method: json.loads(r.settings) for r in cfg.itertuples()}
    setup = pd.read_csv(RESULTS / f"{name}_setup.csv").set_index("kind")
    stages = event.groupby("method")[list(STAGES)].sum().reset_index()
    stages.to_csv(RESULTS / f"{name}_stages.csv", index=False)
    scorebook = []
    for k in a.method:
        s = plan[k]
        book = setup.loc[s["kind"]]
        z = event[event.method == k]
        policy = 0 if "option" in s or "old" in s else book.policy_bytes
        scorebook.append(
            dict(
                method=k,
                shared=book.fixed + policy,
                allowance=s.get("cap", 0),
                overruns=(z.tokens > z.n * s["cap"]).sum() if "cap" in s else 0,
                padded=z.padded.sum() / z.n.sum() if "cap" in s else np.nan,
            )
        )
    a = a.merge(pd.DataFrame(scorebook), on="method")
    a.to_csv(path, index=False)
    if "fixed8" not in plan:
        return
    ref = a[a.method == "fixed8"].iloc[0]
    rival = a.method.map(
        lambda k: "old" in plan[k] or "option" in plan[k] or plan[k]["kind"] == "dlocal"
    )
    diff = pd.read_csv(RESULTS / f"{name}_diff.csv")
    out = []
    for tolerance in (0, 0.01):
        allowed = (a.f1 >= ref.f1 - tolerance) & (a.hit >= ref.hit - tolerance)
        for group, mask in [
            ("legacy", a.method.isin(TRANSFER)),
            ("direct", rival),
            ("every", a.method != "fixed8"),
        ]:
            external = a[mask & allowed].sort_values("seconds")
            if external.empty:
                continue
            best = external.iloc[0]
            for k in a[~a.method.isin(TRANSFER)].itertuples():
                if k.method == best.method:
                    ratio, lo, hi = 1.0, 1.0, 1.0
                else:
                    d = diff[(diff.method == k.method) & (diff.baseline == best.method)].iloc[0]
                    ratio, lo, hi = d.ratio, d.lo, d.hi
                out.append(
                    dict(
                        tolerance=tolerance,
                        family=group,
                        method=k.method,
                        passes=bool(allowed.loc[k.Index]),
                        baseline=best.method,
                        seconds=k.seconds,
                        control=best.seconds,
                        ratio=ratio,
                        lo=lo,
                        hi=hi,
                        vs8=ref.seconds / k.seconds,
                        f1=k.f1,
                        hit=k.hit,
                    )
                )
    if out:
        write(name + "_decisions", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="queue_live")
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--split", default="test", choices=["test", "tune", "adv"])
    p.add_argument("--profile", action="store_true")
    p.add_argument("--methods", nargs="+")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    if a.report:
        report(a.name, a.split)
    else:
        run(a.name, a.split, a.n, a.block, a.batch, a.profile, a.methods)
