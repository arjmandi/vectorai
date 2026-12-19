"""Timed answer service. Do not fit or update the policy from any experimental reply."""

import json
import resource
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
from src.recovery import OPEN, TARGETS, Recipe
from src.recovery_device import RecoveryReader

from . import focus_live, reopening_live
from .common import write
from .lens_live import sync
from .live import population
from .queue_live import prepare
from .recovery_fit import SAVE, restore
from .recovery_panels import RANGES, read
from .recovery_select import selected

LOCK = OUT / "recovery-live.json"
PRIMARY = "need_core_protected"
OLD = (
    "fixed8",
    "only",
    "fixed1",
    "fixed2",
    "fixed4",
    "direct_0.015",
    "single_96",
    "single_128",
    "scan_overall_primary_96",
    "scan_overall_primary_112",
    "rescan_adaptive_primary_112",
    "open_reference_entry",
    "open_faithful_2",
    "open_faithful_3",
    "open_fixed_response_winner_3",
)
NEW = (
    PRIMARY,
    PRIMARY + "_use_once",
    PRIMARY + "_use_direct",
    PRIMARY + "_use_without",
    PRIMARY + "_use_path",
    PRIMARY + "_original",
    PRIMARY + "_unweighted",
    PRIMARY + "_128",
    PRIMARY + "_160",
    PRIMARY + "_224",
    "path_core_protected",
    "path_core_protected_224",
    "need_core_ordinary",
    "path_core_ordinary",
    "need_direct_protected",
    "need_once_protected",
    "alternative_protected",
    "alternative_ordinary",
)


def edition():
    labels, recipes = selected()
    prior = json.loads(reopening_live.FROZEN.read_bytes())["methods"]
    plan = {key: prior[key] for key in OLD}
    for key in NEW:
        cfg = recipes[labels[key]]
        plan[key] = dict(kind="single", op=dict(cap=cfg.cap), recovery=asdict(cfg))
    return focus_live.deduplicate(plan)


def cost(cfg):
    if "recovery" not in cfg:
        return reopening_live.cost(cfg)
    k = cfg["recovery"]
    keys = [k["task"], k["start"].split("-")[0]]
    return sum((SAVE / (t + ".cbm")).stat().st_size for t in keys if t in (*OPEN, *TARGETS))


def services(bind, menu):
    priors = {k: v for k, v in menu.items() if "recovery" not in v}
    old = reopening_live.instantiate(bind, priors) if priors else {}
    models = {k: restore(k) for k in (*OPEN, *TARGETS)}
    for k, cfg in menu.items():
        if "recovery" in cfg:
            old[k] = RecoveryReader(bind["single"][0], Recipe(**cfg["recovery"]), models)
    return old


def check_meter(data, svc, replies, info):
    ids, calls = svc.latest
    n = len(replies)
    if ids.shape != (n, 8) or ids.min() < 0 or ids.max() >= len(data.docs):
        raise ValueError("Invalid proposal")
    if not np.all(np.sort(calls.order, axis=1) == np.arange(8)):
        raise ValueError("Missing or repeated rank")
    if not (
        info["pairs"] == info["reads"]
        and info["raw"] == info["tokens"] <= info["padded"]
        and info["waves"] <= 2
        and info["opening_tokens"] + info["repeated_tokens"] <= info["raw"]
    ):
        raise ValueError("Missing charges")
    if not all(r.passage == ids[i, r.rank - 1] for i, r in enumerate(replies)):
        raise ValueError("Rank or answer differs")
    if not np.array_equal(calls.answer.visits, (calls.opening > 0) + calls.second.sum(1)):
        raise ValueError("Wrong number of calls")
    return np.stack((ids, calls.order), axis=1).astype("i")


def smoke(plan):
    mx.set_default_device(mx.cpu)
    source = squad("check")
    indices = population(source)[:13]
    q = [source.queries[j] for j in indices]
    docids = list(dict.fromkeys(source.labels[indices].tolist() + list(range(15))))
    docs = [source.docs[i] for i in docids]
    encoder, network = Net("bge", mx.float32), Net("reader", mx.float32)
    head = Head("main", mx.float32)
    home = CACHE / "recovery_sample"
    encode(home, encoder, head, docs, 8)
    reader = Reader(
        home, encoder, network, head, json.loads((OUT / "pointer_main.json").read_bytes())
    )
    menu = services({"single": (reader,)}, {k: v for k, v in plan.items() if "recovery" in v})
    rows = []
    for key, svc in menu.items():
        replies, log = serve(svc, q, sync)
        check_meter(source, svc, replies, log)
        for t in replies:
            if not t.answer or t.answer != docs[t.passage][t.left : t.right]:
                raise ValueError("Missing text")
        if log["tokens"] > len(q) * plan[key]["op"]["cap"]:
            raise ValueError("Meter error")
        rows.append(
            dict(
                method=key,
                bytes=cost(plan[key]),
                tokens=log["tokens"],
                n=len(q),
                calls=log["reads"],
                repeat=log["reread"],
                pads=log["padded"],
            )
        )
        print(key, log["tokens"], log["reads"], log["reread"], flush=True)
    write("recovery_smoke", rows)


def panel(job):
    if job in ("test", "pilot"):
        return squad("test" if job == "test" else "check")
    if job in RANGES:
        return next(d for k, d in read() if k == job)
    raise ValueError(job)


def run(job, plan, block=128):
    name = "recovery_live_" + job
    data = panel(job)
    pool = population(data)
    n = 128 if job == "pilot" else 10_000
    if len(pool) < n + 16:
        raise ValueError("Missing warmups")
    ids = pool[:n]
    warm = [data.queries[j] for j in pool[-16:]]
    if len(set(warm) | {data.queries[i] for i in ids}) != n + 16:
        raise ValueError("Question collision")
    readers = prepare(name, data.docs, plan)
    t0 = sync()
    menu = services(readers, plan)
    extra_load = sync() - t0
    write(
        name + "_plan",
        [
            dict(method=k, kind=v["kind"], policy=cost(v), settings=json.dumps(v, sort_keys=True))
            for k, v in plan.items()
        ],
    )
    output = {k: [] for k in plan}
    for policy in menu.values():
        serve(policy, warm, sync)
    t0 = sync()
    rng = np.random.default_rng(864219)
    events = []
    file = RESULTS / (name + "_events.csv")
    strata = []
    for start in range(0, n, block):
        rows = ids[start : start + block]
        qs = [data.queries[j] for j in rows]
        orders = {}
        for pos, key in enumerate(rng.permutation(list(plan)).tolist()):
            replies, log = serve(menu[key], qs, sync)
            if "op" in plan[key] and log["tokens"] > len(rows) * plan[key]["op"]["cap"]:
                raise ArithmeticError("Paid budget exceeded")
            if "recovery" in plan[key]:
                orders[key] = check_meter(data, menu[key], replies, log)
            output[key].extend(focus_live.record(data, rows, replies))
            events.append(dict(method=key, block=start // block, n=len(qs), position=pos, **log))
        where = orders[PRIMARY]
        if not all(np.array_equal(v, where) for v in orders.values()):
            raise ArithmeticError("Proposal instability within block")
        strata.append(where)
        if start % (2 * block) == 0 or start + len(rows) == len(ids):
            print(
                name, start + len(rows), n, round(sync() - t0, 1), mx.get_peak_memory(), flush=True
            )
            pd.DataFrame(events).to_csv(file, index=False)
    write(
        name + "_runtime",
        [
            dict(
                split=job,
                requests=n,
                warmups=len(warm),
                block=block,
                batch=32,
                methods=len(menu),
                extra_load=extra_load,
                seconds=sync() - t0,
                gpu=mx.get_peak_memory(),
                host=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        ],
    )
    np.savez_compressed(
        RESULTS / (name + ".npz"),
        proposals=np.concatenate(strata),
        **{k: np.asarray(v, "d") for k, v in output.items()},
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "plan":
            book = edition()
            LOCK.write_text(json.dumps(book, indent=2) + "\n")
            print("methods", len(book["methods"]), book["aliases"], flush=True)
        else:
            sealed = json.loads(LOCK.read_bytes())
            if edition() != sealed:
                raise ValueError("Policy settings changed")
            plans = sealed["methods"]
            if job == "smoke":
                smoke(plans)
            else:
                run(job, plans)
