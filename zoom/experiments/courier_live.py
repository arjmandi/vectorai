"""Rebuild one index per class and serve a frozen set of distinct requests with each method."""

import argparse
import csv
import json
import resource

import mlx.core as mx
import numpy as np
import pandas as pd

from src.aperture import Head
from src.courier import Live, Package
from src.courier_contract import (
    BATCH,
    BLOCK,
    CONTROL,
    JOBS,
    SEED,
    audit,
    decode,
    selection,
    tags,
    validate_lists,
    verify_words,
)
from src.data import CACHE, OUT, RESULTS
from src.edge_data import digest
from src.focus_service import Service, serve
from src.lens import Reader
from src.lens import write as encode
from src.net import PROMPT, Net
from src.outside_io import checkpoint
from src.recovery import Recipe
from src.recovery_device import RecoveryReader
from src.vertex_study import verify

from . import recheck_fit, recovery_fit
from .common import write
from .lens_live import sync
from .outside_read import chosen
from .recovery_live import panel
from .recovery_panels import workload

HOME = CACHE / "courier"


def path(job):
    if job not in (*JOBS, "pilot"):
        raise ValueError("Check panel")
    return HOME / f"{job}.npz"


def records(stem):
    with (RESULTS / f"{stem}.csv").open() as f:
        return list(csv.DictReader(f))


def inventory():
    verify("COURIER-PLAN.sha256")
    verify("RECOVERY_SERVICE_FIT.sha256")
    verify("RECOVERY_TREES.sha256")
    verify("RECHECK-RESULTS.sha256")
    old = json.loads((OUT / "recovery-live.json").read_bytes())["methods"]
    rows = []
    for name in CONTROL:
        spec = old[name]
        extra = (
            0
            if name == "fixed8"
            else (recovery_fit.SAVE / (spec["recovery"]["task"] + ".cbm")).stat().st_size
        )
        rows.append(
            dict(
                method=name,
                category=spec["kind"],
                policy="prior",
                aliases=name,
                settings=json.dumps(spec, sort_keys=True),
                tree_bytes=extra,
                student_bytes=0,
            )
        )
    for name, aliases in selection(records("recheck_selection")).items():
        p = decode(name)
        kind = p.probe.kind
        size = 0
        if kind != "original":
            verify("OUTSIDE-" + kind.upper() + ".sha256")
            (sel,) = records("outside_selected_" + kind)
            size = checkpoint(kind, int(sel["epoch"])).stat().st_size
        tasks = [p.task]
        if p.route in ("last", "free"):
            tasks.append("pair")
        tree = sum(recheck_fit.file(kind, t).stat().st_size for t in tasks)
        rows.append(
            dict(
                method=name,
                category="single",
                policy="new",
                aliases="|".join(aliases),
                settings=name,
                tree_bytes=tree,
                student_bytes=size,
            )
        )
    return rows


def prepare(docs, job):
    start = sync()
    encoder, network = Net("bge"), Net("reader")
    encoder.embed(["warm encoder"])
    network.batch([("Which word?", "Just one word.")])
    basic = sync() - start
    shared = sum((CACHE / x / "model.safetensors").stat().st_size for x in ("bge", "reader"))
    shared += (OUT / "prior.cbm").stat().st_size
    pointer = json.loads((OUT / "pointer_main.json").read_bytes())
    reports = []
    readers = {}
    for category in ("direct", "single"):
        t = sync()
        head = Head("main") if category == "single" else None
        extra = sync() - t
        fixed = shared + ((OUT / "aperture-main.safetensors").stat().st_size if head else 0)
        home = HOME / job / category
        t0 = sync()
        size = encode(home, encoder, head, docs, 8)
        t1 = sync()
        r = Reader(home, encoder, network, head, pointer)
        t2 = sync()
        if list(r.pages) != docs:
            raise ValueError("Index text changed")
        reports.append(
            dict(
                category=category,
                docs=len(docs),
                tokens=len(r.docs.token),
                index_bytes=size,
                shared_bytes=fixed,
                shared=basic,
                head=extra,
                build=t1 - t0,
                reopen=t2 - t1,
            )
        )
        readers[category] = r
        print("index", job, category, size, round(t2 - t0, 3), flush=True)
    return readers, reports


def services(readers, rows):
    cache = {}
    trees = {}
    result = {}
    for row in rows:
        key = row["method"]
        r = readers[row["category"]]
        if row["policy"] == "prior":
            cfg = json.loads(row["settings"])
            if key == "fixed8":
                result[key] = Service(r, {}, cfg, BATCH)
            else:
                k = Recipe(**cfg["recovery"])
                if not k.start.startswith("fixed"):
                    raise ValueError("Unexpected opening")
                result[key] = RecoveryReader(r, k, {k.task: recovery_fit.restore(k.task)}, BATCH)
            continue
        p = decode(key)
        kind = p.probe.kind
        if kind not in cache:
            w, frozen, _, _ = chosen(kind)
            mx.eval(w, frozen)
            cache[kind] = w, frozen
        for task in [p.task, "pair"] if p.route in ("last", "free") else [p.task]:
            if (kind, task) not in trees:
                trees[kind, task] = recheck_fit.restore(kind, task)
        pack = Package(p, *cache[kind], trees[kind, p.task], trees.get((kind, "pair")))
        result[key] = Live(r, pack, BATCH)
    if len(result) != len(rows):
        raise ValueError("Duplicated service")
    return result


def inspect(svc, table, log, qlen, dl):
    if (
        len(table) != len(qlen)
        or table[:, 3].sum() != log["reads"]
        or table[:, 4].sum() != log["tokens"]
    ):
        raise ArithmeticError("Missing request count")
    if isinstance(svc, Live):
        return audit(svc.package.plan, svc.latest, table, log, qlen, dl, BATCH)
    if isinstance(svc, RecoveryReader):
        ids, sale = svc.latest
        validate_lists(ids, sale.order)
        if not (
            np.array_equal(table[:, 0], ids[np.arange(len(ids)), table[:, 5]])
            and log["tokens"] <= len(table) * svc.policy.cap
            and log["reads"] == log["pairs"]
            and log["raw"] == log["tokens"] <= log["padded"]
        ):
            raise ArithmeticError("Incorrect prior policy accounting")
        return np.stack((ids, sale.order), axis=1).astype("i")
    if not isinstance(svc, Service) or log["reads"] != 8 * len(table):
        raise ValueError("Unexpected baseline")
    return None


def run(job):
    verify("COURIER-LIVE-CODE.sha256")
    verify("COURIER-MENU.sha256")
    rows = records("courier_menu")
    if [{k: str(v) for k, v in x.items()} for x in inventory()] != rows:
        raise ValueError("Service registry changed")
    source = panel(job)
    pool = workload(source)
    n = 128 if job == "pilot" else 10_000
    selection = pool[:n]
    warm = [source.queries[j] for j in pool[-16:]]
    if len(set(warm) | {source.queries[j] for j in selection}) != n + 16:
        raise ValueError("Request collision")
    HOME.mkdir(exist_ok=True, parents=True)
    readers, setup = prepare(source.docs, job)
    t0 = sync()
    menu = services(readers, rows)
    load = sync() - t0
    for svc in menu.values():
        serve(svc, warm, sync)
    t0 = sync()
    tok = readers["single"].encoder.t
    tok.enable_truncation(max_length=384)
    prefix = len(tok.encode(PROMPT).ids)
    dl = readers["single"].docs.length
    if not np.array_equal(dl, readers["direct"].docs.length):
        raise ValueError("Mismatched tokenization")
    groups = []
    history = {k: [] for k in menu}
    rand = np.random.default_rng(SEED)
    bills = []
    stem = "courier_" + job
    for block, start in enumerate(range(0, n, BLOCK)):
        take = selection[start : start + BLOCK]
        requests = [source.queries[j] for j in take]
        parsed = tok.encode_batch([PROMPT + z for z in requests])
        lengths = np.array([len(z.ids) - prefix for z in parsed])
        common = None
        for position, key in enumerate(rand.permutation(list(menu)).tolist()):
            svc = menu[key]
            replies, log = serve(svc, requests, sync)
            verify_words(source.docs, replies)
            table = tags(replies)
            order = inspect(svc, table, log, lengths, dl)
            if order is not None:
                if common is not None and not np.array_equal(order, common):
                    raise ArithmeticError("Changed source list or priority")
                common = order
            history[key].append(table)
            bills.append(dict(method=key, block=block, n=len(take), position=position, **log))
        if common is None:
            raise ArithmeticError("No reference groups")
        groups.append(common)
        if block % 3 == 0 or start + len(take) == n:
            print(
                job,
                block,
                start + len(take),
                n,
                round(sync() - t0, 2),
                mx.get_peak_memory(),
                flush=True,
            )
            pd.DataFrame(bills).to_csv(HOME / (job + "-progress.csv"), index=False)
    used = sync() - t0
    target = path(job)
    np.savez_compressed(
        target,
        questions=selection,
        proposals=np.concatenate(groups),
        **{k: np.concatenate(v) for k, v in history.items()},
    )
    pd.DataFrame(bills).to_csv(RESULTS / (stem + "_blocks.csv"), index=False)
    write(stem + "_setup", setup)
    write(
        stem + "_run",
        [
            dict(
                panel=job,
                requests=n,
                warmups=len(warm),
                block=BLOCK,
                batch=BATCH,
                methods=len(rows),
                load_s=load,
                wall_s=used,
                host=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                gpu=mx.get_peak_memory(),
                sha256=digest(target),
            )
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("menu", "pilot", *JOBS))
    x = p.parse_args()
    if x.job == "menu":
        write("courier_menu", inventory())
    else:
        run(x.job)
