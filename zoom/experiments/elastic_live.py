"""Fresh CPU requests. Only the first probabilities are shared across display timings."""

import json
import os
import resource
import sys
import time

import numpy as np

from src.clause_bert import Public, prepare
from src.clause_data import read
from src.clause_serve import extract
from src.clean_serve import packed, payload
from src.elastic import display
from src.hinge_plan import decide, prices
from src.marker_channel import features, forecast
from src.marker_plan import Panel
from src.marker_service import execute, located, recover
from src.opinion_buy import order

from .clean_live import clocks
from .elastic_select import MAIN, selected
from .hinge_order import settings
from .laya_fetch import prepare as artifact
from .marker_fit import MODEL, stored
from .marker_inputs import AREA, book_inputs
from .marker_live import first

PACKED = ("laya", "batch17")
JOBS = (
    "none",
    "complete_16",
    MAIN,
    "primary_16",
    "constant_16",
    "entropy_16",
    "mixed10_32",
    "mixed10_8",
    "all",
    *PACKED,
)
VIEW = ("fixed", "elastic", "half", "reserve", "slope")


def directory(stage):
    if stage not in ("pilot", "test"):
        raise ValueError("Check stage")
    return AREA / ("elastic-" + stage)


def model_reply(book, docs, pool, name):
    start = time.perf_counter()
    setup = ["spec", "shared", "lexical", "hinge"]
    paid = visible = np.zeros(0, bool)
    calls = tokens = 0
    prepare_s = allocate = expert = update = 0.0
    if name in PACKED:
        p, t, work = packed(pool["models"]["public"], book, docs, 4 if name == "laya" else 17)
        if p.min() < -1e-6 or p.max() > 1.0 + 1e-6:
            raise ArithmeticError("Invalid public score")
        p = np.clip(p, 0, 1)
        setup = ["laya"]
        tau = 0.88
        initial = time.perf_counter() - start
    else:
        more = name != "none"
        rule, _, div = name.partition("_")
        prep, t, work = first(book, docs, pool, more)
        p = prep["one_new"]
        tau = pool["cuts"][rule]
        t0 = time.perf_counter()
        initial = t0 - start
        if more:
            setup.extend(["specialist", "channel"])
            model = pool["channel"]
            windows = prepare(docs, book.keys, book.claims)
            prep.update(located(book, windows))
            t1 = time.perf_counter()
            x = features(book, prep)
            if name == "all":
                paid = np.ones(len(windows), bool)
                visible = np.ones(p.size, bool)
                pred = {"plain": x.first}
            else:
                g = Panel.load(book, prep, np.arange(len(book)))
                pred = forecast(x, model)
                bids = prices(book, pred, [rule])
                plan = decide([g], prep, pred, int(div), [rule], bids)[rule]
                paid, visible = plan.paid, plan.shown
            t2 = time.perf_counter()
            y, calls, tokens = execute(book, windows, prep, paid, visible, pool["specialist"])
            t3 = time.perf_counter()
            p = recover(
                x, pred, model, {"prior": "plain", "update": "continuous"}, visible, y
            ).reshape(t.shape)
            t4 = time.perf_counter()
            prepare_s = t1 - t0
            allocate = t2 - t1
            expert = t3 - t2
            update = t4 - t3
    elapsed = time.perf_counter() - start
    if not np.isfinite(p).all():
        raise ValueError("Unusable answer")
    facts = dict(
        reader=name,
        n=len(book),
        statements=len(book) * len(book.keys),
        first=initial,
        prepare=prepare_s,
        allocate=allocate,
        expert=expert,
        update=update,
        base=elapsed,
        threshold=tau,
        specialty=calls,
        specialty_tokens=tokens,
        specialty_padded=calls * 512,
        released=int(visible.sum()),
        all_input=work["input_tokens"] + tokens,
        **work,
    )
    return dict(p=p, t=t.astype(np.int8), paid=paid, visible=visible), setup, facts


def delivery(book, p, t, tau, rule):
    start = time.perf_counter()
    mask = display(book, p, [rule])[0][rule]
    t1 = time.perf_counter()
    message = payload(book, p, t, tau, mask)
    last = time.perf_counter()
    return mask, dict(rule=rule, view=t1 - start, emit=last - t1, bytes=len(message))


def prepare_pool():
    start = time.perf_counter()
    frozen = artifact()
    elapsed = time.perf_counter() - start
    pool, s = clocks(frozen)
    s["artifacts"] = elapsed
    t = time.perf_counter()
    pool["specialist"] = Public()
    s["specialist"] = time.perf_counter() - t
    t = time.perf_counter()
    pool["channel"] = stored(MODEL)
    s["channel"] = time.perf_counter() - t
    t = time.perf_counter()
    pool["cuts"] = settings()["threshold"]["continuous"]
    s["hinge"] = time.perf_counter() - t
    if selected()["best"] != "half":
        raise ValueError("Display schedule changed")
    return pool, s


def jobs(n):
    g = np.random.default_rng(8271)
    h = np.random.default_rng(8272)
    for _ in range(n):
        yield [(str(job), [str(k) for k in h.permutation(VIEW)]) for job in g.permutation(JOBS)]


def run(stage, restart=False):
    root = directory(stage)
    root.mkdir(exist_ok=True, parents=True)
    pool, s = prepare_pool()
    (root / ("setup_restart.json" if restart else "setup.json")).write_text(
        json.dumps(s, indent=2) + "\n"
    )
    print("prepared", s, flush=True)
    book = read("test" if stage == "test" else "dev")
    docs = book_inputs(book)
    groups = order(book.text)
    if stage == "pilot":
        groups = [groups[0][:1]]
    for j, (ids, units) in enumerate(zip(groups, jobs(len(groups)), strict=True)):
        file = root / f"group_{j}.npz"
        schedule = json.dumps(units)
        if restart and file.exists():
            with np.load(file) as h:
                if h["schedule"].item() != schedule or not np.array_equal(h["ids"], ids):
                    raise ValueError("Work order changed")
            continue
        b = extract(book, ids)
        texts = [docs[k] for k in ids]
        traces = dict(schedule=np.asarray(schedule), ids=ids)
        invoices = []
        for i, (job, rules) in enumerate(units):
            reply, setup, row = model_reply(b, texts, pool, job)
            for k, value in reply.items():
                traces[f"{job}_{k}"] = value
            for z, k in enumerate(rules):
                mask, bill = delivery(b, reply["p"], reply["t"], row["threshold"], k)
                traces[f"{job}_view_{k}"] = mask
                seconds = row["base"] + bill["view"] + bill["emit"]
                peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                invoices.append(
                    dict(
                        group=j,
                        number=i,
                        index=z,
                        cold=sum(s[t] for t in setup),
                        peak=peak,
                        seconds=seconds,
                        **row,
                        **bill,
                    )
                )
            print(
                stage,
                j,
                i,
                job,
                row["specialty"],
                row["all_input"],
                round(row["base"], 4),
                peak,
                flush=True,
            )
        traces["invoice"] = np.asarray(json.dumps(invoices, allow_nan=False))
        with open(root / "current.part", "wb") as stream:
            np.savez_compressed(stream, **traces)
        os.replace(root / "current.part", file)
    print("finish", stage, len(groups), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], "resume" in sys.argv)
