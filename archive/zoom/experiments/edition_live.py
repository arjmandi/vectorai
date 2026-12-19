"""Fresh all-CPU book services, including acquisition, serialization and actual paid responses."""

import argparse
import copy
import gc
import json
import tempfile
from time import perf_counter as clock

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier

from src.acquire_service import Index
from src.book_heat import Heat
from src.connections import Dictionary
from src.data import CACHE, RESULTS
from src.dictionary_index import StaticBook
from src.edition_service import formatted, nominate, quote, service, verify
from src.edition_spend import Direct
from src.fragments import windows
from src.native import extension
from src.review_tokens import Tape

from .acquire_eval import Measure
from .boundary_select import SPEC
from .build_live import LAZY, Server, batch, deposit, needed, setup
from .common import write
from .dictionary_choice import PLAN
from .dictionary_data import fitted, table_set
from .dictionary_fetch import HOME as TABLE_DIR
from .dictionary_fit import GROUPS, model
from .dictionary_scores import settings
from .edition_budget import GATE
from .edition_budget import model as spend_model
from .edition_fit import HOME, restore
from .edition_kernel import infer
from .edition_select import DECISION
from .hop_data import titles
from .price_live import size
from .race_data import tokenizer
from .race_model import checkpoint, predict
from .race_model import model as network
from .volume_data import BASE, full

LEGACY = ("lex", "guided", "late", "local", "thin", "uniform")
STATIC = ("table", "direct", "rich")
FEES = ("front", "quote", "buy", "pack", "infer", "finish")
FIELDS = ("budget", "spent", "pairs", "late", "skipped", "output")
OPT = HOME / "timed.json"
TRACE = CACHE / "dictionaries" / "timed"


def options():
    spec = json.loads(DECISION.read_bytes())["three"]
    buy = json.loads(GATE.read_bytes())
    selection = json.loads(SPEC.read_bytes())
    policies = {}
    for k in (4, 8, 16, 32):
        policies[f"fixed_{k}"] = dict(kind="number", anchor=k, after=spec["fixed"][str(k)])
    policies["rule_blend_8"] = dict(kind="number", anchor=8, after=spec["rules"]["blend"])
    for k in (4, 8, 16):
        for name in sorted({buy["best"], buy["simple"]}) if k == 8 else [buy["best"]]:
            policies[f"buyer_{name}_{k}"] = dict(
                kind="buyer", anchor=k, option=name, after=spec["pooled"]
            )
    for name in ("fastest", "largest"):
        row = selection[name]
        k = row["anchor"]
        option = dict(names=row["names"], duty=row["duty"], number=False)
        after = spec["pooled"] if row["rule"] == "pooled" else spec["rules"]["law16"]
        policies[f"resolve_{name}_{k}"] = dict(kind="list", options=option, anchor=k, after=after)
    controls = json.loads(PLAN.read_bytes())["three"]
    clocked = pd.read_csv(RESULTS / "edition_kernel.csv")
    assert clocked.maximum.max() < 6.0e-5
    solver = clocked.groupby("method").seconds.sum().idxmin()
    return dict(
        policies=policies,
        static={k: controls["price"][k] for k in STATIC},
        solver=solver,
        checker=settings()[1],
    )


def seed():
    cfg = options()
    OPT.write_text(json.dumps(cfg, sort_keys=True, indent=2) + "\n")
    print(len(cfg["policies"]), cfg["solver"], cfg["checker"], flush=True)


def build_static(j, x, tables, token):
    clocked = []

    def create(name, fn):
        t = clock()
        value, amount = deposit(fn())
        clocked.append(dict(book=j, item=name, seconds=clock() - t, bytes=amount))
        return value

    def pieces():
        ptr, _, segments = windows(x["docs"])
        return ptr, tables["sse"].encode(segments)

    base = create("base", lambda: StaticBook(x, tables, ("static",)))
    more = copy.copy(base)
    more.local = create("topics", lambda: Dictionary.build(x["docs"]))
    more.heat = create("directions", lambda: Heat.from_rows(more.bank["sse"]))
    more.ptr, more.pieces = create("short", pieces)
    books = {"table": base, "rich": more, "direct": copy.copy(more)}
    for k in books:
        books[k].blocks = GROUPS[k]
    t = clock()
    with tempfile.TemporaryFile(dir=CACHE) as f:
        Tape.write(token, x["docs"], f)
        f.flush()
        amount = f.tell()
        f.seek(0)
        tape = Tape.open(f)
    clocked.append(dict(book=j, item="tape", seconds=clock() - t, bytes=amount))
    return books, tape, clocked


class Desk:
    def __init__(self):
        self.opts = json.loads(OPT.read_bytes())
        assert self.opts == options()
        self.server = Server()
        self.load = self.server.times.copy()
        t = clock()
        self.tables = table_set()
        used = sum(size(TABLE_DIR / tag) for tag in self.tables if tag != "mrl") + size(
            CACHE / "static" / "0_StaticEmbedding"
        )
        self.load.append(dict(model="tables", seconds=clock() - t, bytes=used))
        t = clock()
        self.models = fitted()
        self.selector = {k: CatBoostClassifier().load_model(str(model(k))) for k in STATIC}
        used = (
            sum(model(k).stat().st_size for k in STATIC)
            + (BASE / "topic-lex--1.cbm").stat().st_size
        )
        self.load.append(dict(model="static_heads", seconds=clock() - t, bytes=used))
        t = clock()
        self.token = tokenizer()
        family, ep = self.opts["checker"].split("-")
        self.reader = network(family, int(ep))
        used = size(CACHE / "ettin") + checkpoint(family, int(ep)).stat().st_size
        self.load.append(dict(model="checker", seconds=clock() - t, bytes=used))
        t = clock()
        self.rule = restore(-1)
        self.direct = Direct.load(spend_model())
        used = sum(
            f.stat().st_size
            for f in HOME.iterdir()
            if f.is_file() and ("_-1." in f.name or f.suffix == ".json")
        )
        self.load.append(dict(model="buyer", seconds=clock() - t, bytes=used))
        for key in (
            "acquire",
            "demand",
            "review_spend",
            "list_trade",
            "marginal_sets",
            "offer_sets",
        ):
            extension(key)

    def verify(self, tokens):
        kind = self.opts["solver"]
        if kind == "base16":
            return predict(self.reader, tokens)
        return infer(self.reader, tokens, int(kind[4:]))

    @torch.inference_mode()
    def warm(self):
        docs = ["A visitor stopped at the cottage."] * 16
        next(iter(self.server.build(docs)))
        self.server.dense.embed(docs, 512, 16)
        self.server.query(docs)
        for t in self.tables.values():
            t.encode(docs)
        self.verify([np.array(b.ids, "i") for b in self.token.encode_batch([(d, d) for d in docs])])

    def static(self, book, tape, questions, name):
        a = clock()
        inputs = nominate(
            book, questions, self.tables, self.models, self.selector[name], GROUPS[name]
        )
        mid = clock()
        ids, y, word = inputs
        w = book.text
        i, j, h, answers = formatted(w, ids, y, self.opts["static"][name], word)
        end = clock()
        verify(w, i, j, h, answers)
        info = dict(front=mid - a, finish=end - mid, output=sum(map(len, answers)))
        if name != "rich":
            return i, j, info, None, 0.0
        t = clock()
        store = quote(book, self.token, tape, questions, inputs)
        return i, j, info, store, clock() - t


def package(components, tag):
    if tag in LEGACY:
        need = needed(tag)
    elif tag == "table":
        need = ["base"]
    else:
        need = ["base", "topics", "directions", "short"]
        if tag not in STATIC:
            need.append("tape")
    active = [v for v in components if v["item"] in need]
    assert len(need) == len(active)
    return sum(v["seconds"] for v in active), sum(v["bytes"] for v in active)


def event(j, key, start, n, data, extra=0, added=0.0):
    return dict(
        book=j,
        method=key,
        start=start,
        n=n,
        **{k: data.get(k, 0) for k in (*FEES, *FIELDS)},
        addition=added,
        bytes=extra,
        seconds=sum(data.get(k, 0) for k in FEES),
    )


def archive(j, part, outputs):
    records = {"names": np.asarray(list(outputs))}
    for key in ("a", "b"):
        records[key] = np.stack(
            [np.vstack([r[int(key == "b")] for r in rows]) for rows in outputs.values()]
        )
    np.savez(TRACE / f"{part}-{j}.npz", **records)
    return records


def fees_after(j, part, log, components, outputs):
    records = archive(j, part, outputs)
    block = pd.DataFrame(log)
    ev = Measure(j) if part != "smoke" else None
    rows = []
    for h, key in enumerate(records["names"].tolist()):
        v = block[block.method == key].sort_values("start")
        assert np.all(v.budget >= v.spent)
        cold, bytes_ = package(components, key)
        cost = v.seconds.sum()
        billed = v.spent.sum()
        ranked = records["a"][h]
        priced = records["b"][h]
        metrics = ev.evaluate(ranked, priced) if ev is not None else {}
        first = cold + v.seconds.iloc[0]
        rows.append(
            dict(
                book=j,
                method=key,
                n=v.n.sum(),
                eligible=int(ev.use.sum()) if ev else 0,
                write=cold,
                ask=cost,
                total=cold + cost,
                first=first,
                rest=cost - v.seconds.iloc[0],
                bytes=bytes_ + v.bytes.sum(),
                **{name: v[name].sum() for name in (*FEES, *FIELDS, "addition")},
                **metrics,
            )
        )
        print(j, key, len(ranked), round(cold + cost, 3), billed, flush=True)
    return rows


@torch.inference_mode()
def one(server, j, part):
    r = np.random.default_rng(83401 + j)
    source = full(j)
    stream = source["questions"]
    # Donation of future inputs to the writer would violate this test.
    x = {k: source[k] for k in ("docs", "offsets")}
    if part == "smoke":
        x = {k: v[:620] for k, v in x.items()}
        stream = stream[:3]
    assert len(set(stream)) == len(stream)
    assets, components = setup(server.server, j, x)
    books, tape, posts = build_static(j, x, server.tables, server.token)
    components.extend(posts)
    banks = {k: Index(len(x["docs"])) if k in LAZY else assets["late"] for k in LEGACY}
    extras = list(server.opts["policies"])
    outputs = {k: [] for k in (*LEGACY, *STATIC, *extras)}
    log = []
    for start in range(0, len(stream), 32):
        qs = stream[start : start + 32]
        n = len(qs)
        source_rows = None
        for key in r.permutation((*LEGACY, *STATIC)).tolist():
            if key in LEGACY:
                a, b, t = batch(server.server, key, assets, banks[key], qs)
                dt = t["seconds"] - t["show"] - t["read"]
                detail = dict(front=dt, finish=t["show"], infer=t["read"], output=t["output"])
                log.append(event(j, key, start, n, detail, t["bytes"], t["build"]))
            else:
                a, b, t, store, paid = server.static(books[key], tape, qs, key)
                log.append(event(j, key, start, n, t))
                if key == "rich":
                    source_rows = (store, t["front"], paid)
            outputs[key].append((a, b))
        store, front, paid = source_rows
        for key in r.permutation(extras).tolist():
            option = server.opts["policies"][key]
            a, b, u = service(store, option, server.rule, server.direct, server.verify)
            outputs[key].append((a, b))
            log.append(event(j, key, start, n, dict(front=front, quote=paid, **u)))
            print("service", j, start, key, round(u["infer"], 2), u["pairs"], flush=True)
    return fees_after(j, part, log, components, outputs), log, components


def run(part):
    TRACE.mkdir(parents=True, exist_ok=True)
    base = "edition_live_" + part
    torch.set_num_threads(2)
    server = Desk()
    server.warm()
    if part != "smoke":
        write(base + "_load", server.load)
    groups = [16] if part in ("smoke", "pilot") else titles("test")
    fees, events, assets = [], [], []
    for j in groups:
        gc.collect()
        bills, work, parts = one(server, j, part)
        fees.extend(bills)
        events.extend(work)
        assets.extend(parts)
        if part != "smoke":
            write(base + "_books", fees)
            write(base + "_events", events)
            write(base + "_assets", assets)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["plan", "smoke", "pilot", "test"])
    part = p.parse_args().part
    if part == "plan":
        seed()
    else:
        run(part)
