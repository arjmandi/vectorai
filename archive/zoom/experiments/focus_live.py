"""Live verification trial. Each method reads question strings. Unpaid alternatives remain unknown."""

import json
import resource
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pandas as pd

from src.aperture import Head
from src.data import CACHE, OUT, RESULTS, squad
from src.focus_service import Service, serve
from src.lens import Reader
from src.lens import write as encode
from src.net import Net
from src.queue_reader import process
from src.rescan_device import Reopen

from . import paid_parity, queue_live
from .action_fit import axes, model_path
from .common import score, write
from .lens_live import point, sync
from .live import population
from .rescan_choice import DECISION, FIELDS, SAVE
from .return_fit import FOLDER
from .scan_fit import COEF, MODEL, learned
from .scan_select import SAVE as SCANS
from .value_direct import file as vfile
from .value_direct import save as vsave
from .value_read import FOLDER as VALUE
from .value_read import PICK

FROZEN = OUT / "focus-live.json"
LEGACY = (
    "fixed1",
    "fixed2",
    "fixed4",
    "fixed8",
    "only",
    "fixed1r",
    "direct_0.015",
    "mixed_0.015",
    "joint_0.015",
)


def sizes(paths):
    return sum(Path(p).stat().st_size for p in set(paths))


def charge(c):
    if "op" not in c:
        return 0
    op = c["op"]
    method = op.get("method")
    paths = []
    mode = op.get("strategy")
    if mode == "single" or op.get("style") == "reuse" or (mode == "return" and op["start"] > 4):
        paths.extend([model_path("single"), axes("single")])
    if mode in ("value", "risk") or (
        mode == "return" and method not in ("after", "before", "gate")
    ):
        step, seed = json.loads(PICK.read_bytes())["chosen"].split("-")
        paths.append(VALUE / f"reader-{seed}-{step}.npz")
    if mode == "value" and method == "tree":
        paths.extend([vfile(op["k"]), vsave(op["k"])])
    if mode == "return" and method in ("after", "before"):
        paths.extend([FOLDER / (method + ".npz"), FOLDER / (method + ".cbm")])
    if mode == "return" and method == "calibrated":
        paths.append(FOLDER / "coef.npy")
    if "inside" in c:
        from src.inside_service import Schedule

        paths.append(OUT / "inside" / Schedule(**c["inside"]).file())
    if "resume" in c:
        paths.append(SAVE)
    if "scan" in c and c["scan"]["source"] == "cal":
        paths.append(COEF)
    if op.get("style") == "fit":
        paths.append(MODEL)
    return sizes(paths)


def scanning(cfg, step):
    keys = ("style", "weight", "cap")
    op = {k: cfg[k] for k in keys}
    spec = FIELDS if step == "resume" else ("kind", "amount", "source", "steps")
    return dict(kind="single", op=op, **{step: {k: cfg[k] for k in spec}})


def options():
    plan = {}
    prior = json.loads((OUT / "lens.json").read_bytes())
    for k in LEGACY:
        plan[k] = dict(kind="single" if point(prior[k]) else "direct", old=prior[k])
    menu = paid_parity.parameters()
    for name, cfg in menu.items():
        plan[name] = dict(kind="single", op=cfg)
    plan["single_96_round"] = dict(kind="single", op=dict(menu["single_96"], mode="round"))
    for cap in (96, 128):
        plan[f"old_{cap}"] = dict(kind="single", old_pack=True, op=menu[f"single_{cap}"])
    focus = json.loads((OUT / "focus.json").read_bytes())
    inside = json.loads((OUT / "inside" / "routes.json").read_bytes())
    for cap in (96, 128):
        source = plan[f"single_{cap}"]
        for label, rule in focus.items():
            plan[f"cut_{label}_{cap}"] = dict(source, cuts=rule)
        for label, rule in inside.items():
            if label.startswith("primary") or label in ("strict_all", "one_all"):
                plan[f"inside_{label}_{cap}"] = dict(source, inside=rule)
    direct = json.loads(SCANS.read_bytes())
    adaptive = json.loads(DECISION.read_bytes())
    for cap in (96, 112, 128):
        for label in (
            "overall_primary",
            "overall_strict",
            "overall_one",
            "fixed_primary",
            "gap_primary",
        ):
            tag = f"{label}_{cap}"
            plan[f"scan_{tag}"] = scanning(direct[tag], "scan")
        for label in (
            "adaptive_primary",
            "blind_adaptive_primary",
            "prior_primary",
            "adaptive_strict",
        ):
            tag = f"{label}_{cap}"
            plan[f"rescan_{tag}"] = scanning(adaptive[tag], "resume")
        for name, cfg in (
            ("scan", plan[f"scan_overall_primary_{cap}"]),
            ("rescan", plan[f"rescan_adaptive_primary_{cap}"]),
        ):
            plan[f"{name}_inside_{cap}"] = dict(cfg, inside=inside["primary_all"])
            if cap != 112:
                plan[f"{name}_cut_{cap}"] = dict(cfg, cuts=focus["primary"])
                plan[f"{name}_exit_{cap}"] = dict(cfg, inside=inside["primary_exit"])
    for tag in (
        "overall_primary_80",
        "reserve_primary_96",
        "calibrated_primary_96",
        "step_primary_96",
        "paper_0",
        "paper_5",
        "limit_2",
        "limit_3",
        "limit_4",
    ):
        plan[f"scan_{tag}"] = scanning(direct[tag], "scan")
    step = dict(direct["step_primary_96"], steps=1)
    plan["scan_euler_96"] = scanning(step, "scan")
    plan["scan_matched_96"] = scanning(dict(step, steps=0), "scan")
    return plan


def deduplicate(plan):
    kept = {}
    names = {}
    aliases = {}
    for k, v in plan.items():
        key = json.dumps(v, sort_keys=True)
        if key in names:
            aliases[k] = names[key]
        else:
            kept[k] = v
            names[key] = k
    return dict(methods=kept, aliases=aliases)


def freeze():
    stored = deduplicate(options())
    FROZEN.write_text(json.dumps(stored, indent=2) + "\n")
    for k in stored["methods"]:
        c = stored["methods"][k]
        print(k, charge(c), flush=True)
    print("kept", len(stored["methods"]), "aliases", len(stored["aliases"]), flush=True)


def learned_models():
    state = learned()
    return dict(
        **paid_parity.models(),
        scan=state["scan"],
        source_coefficient=state["coef"],
        update=dict(np.load(SAVE)),
    )


class Older:
    def __init__(self, reader, models, cfg, batch=32):
        self.reader, self.model, self.cfg, self.batch = (
            reader,
            models["single"],
            dict(cfg["op"], mode="core"),
            batch,
        )

    def read(self, requests, tick):
        out, padded = process(
            self.reader, requests, self.cfg, self.model, batch=self.batch, tick=tick
        )
        return out, dict(padded=padded, addresses=len(requests) * 8)


def create(reader, models, cfg):
    if "scan" in cfg:
        models = dict(models, coef=models["source_coefficient"])
    if cfg.get("old_pack"):
        return Older(reader, models, cfg)
    return (Reopen if "resume" in cfg else Service)(reader, models, cfg)


def setup(name, data, plan):
    readers = queue_live.prepare(name, data.docs, plan)
    begin = sync()
    models = learned_models()
    menu = {key: create(readers[c["kind"]][0], models, c) for key, c in plan.items()}
    cost = sync() - begin
    return menu, cost


def smoke():
    # Build a tiny check-only service on CPU. Use 32-bit networks for a functional test.
    mx.set_default_device(mx.cpu)
    source = squad("check")
    indices = population(source)[:7]
    questions = [source.queries[j] for j in indices]
    docids = list(dict.fromkeys(source.labels[indices].tolist() + list(range(15))))
    docs = [source.docs[i] for i in docids]
    encoder, network = Net("bge", mx.float32), Net("reader", mx.float32)
    head = Head("main", mx.float32)
    root = CACHE / "focus_smoke_index"
    encode(root, encoder, head, docs, 8)
    reader = Reader(
        root, encoder, network, head, json.loads((OUT / "pointer_main.json").read_bytes())
    )
    models = learned_models()
    saved = deduplicate(options())["methods"]
    rows = []
    for k, c in saved.items():
        y, raw = serve(create(reader, models, c), questions, sync)
        for r in y:
            assert r.answer == docs[r.passage][r.left : r.right] and r.answer
        if "op" in c:
            assert raw["tokens"] <= len(y) * c["op"]["cap"]
        rows.append(
            dict(
                method=k,
                n=len(y),
                tokens=raw["tokens"],
                reads=raw["reads"],
                address=raw["addresses"],
            )
        )
        print(k, raw["tokens"], raw["reads"], raw["addresses"], flush=True)
    write("focus_smoke", rows)


def record(data, part, replies):
    rows = []
    for i, r in zip(part, replies, strict=True):
        text = data.docs[r.passage][r.left : r.right]
        if not text or r.answer != text:
            raise ArithmeticError("Unsupported quotation")
        em, f1 = score(text, data.refs[i])
        hit = float(data.labels[i] == r.passage)
        rows.append(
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
    return rows


def run(plan, name, part, setup=setup, share=charge, block=128):
    split, amount = ("test", 10000) if part == "test" else ("check", 128)
    data = squad(split)
    active = population(data)
    if len(active) < amount + 16:
        raise ValueError("Missing independent warmups")
    ids = active[:amount]
    warm = [data.queries[j] for j in active[-16:]]
    menu, load = setup(name, data, plan)
    write(
        name + "_plan",
        [
            dict(method=k, kind=v["kind"], policy=share(v), settings=json.dumps(v, sort_keys=True))
            for k, v in plan.items()
        ],
    )
    output = {k: [] for k in plan}
    for v in menu.values():
        serve(v, warm, sync)
    t0 = sync()
    rng = np.random.default_rng(864219)
    events = []
    for start in range(0, len(ids), block):
        rows = ids[start : start + block]
        qs = [data.queries[j] for j in rows]
        for order, key in enumerate(rng.permutation(list(plan)).tolist()):
            replies, log = serve(menu[key], qs, sync)
            if "op" in plan[key] and log["tokens"] > len(rows) * plan[key]["op"]["cap"]:
                raise ArithmeticError("Paid budget exceeded")
            output[key].extend(record(data, rows, replies))
            events.append(dict(method=key, block=start // block, n=len(qs), position=order, **log))
        if start % (2 * block) == 0 or start + len(rows) == len(ids):
            print(
                name,
                start + len(rows),
                len(ids),
                round(sync() - t0, 1),
                mx.get_peak_memory(),
                flush=True,
            )
            pd.DataFrame(events).to_csv(RESULTS / (name + "_events.csv"), index=False)
    np.savez_compressed(
        RESULTS / (name + ".npz"), **{k: np.asarray(v, "d") for k, v in output.items()}
    )
    write(
        name + "_runtime",
        [
            dict(
                split=split,
                requests=amount,
                warmups=len(warm),
                block=block,
                batch=32,
                methods=len(menu),
                extra_load=load,
                seconds=sync() - t0,
                gpu=mx.get_peak_memory(),
                host=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        ],
    )


if __name__ == "__main__":
    for phase in sys.argv[1:]:
        if phase == "plan":
            freeze()
        elif phase == "smoke":
            smoke()
        elif phase in ("test", "pilot"):
            run(json.loads(FROZEN.read_bytes())["methods"], "focus_live_" + phase, phase)
        else:
            raise ValueError(phase)
