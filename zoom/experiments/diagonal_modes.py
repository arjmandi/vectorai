"""Choose an implementation using only unlabelled fitting questions."""

import csv
import json
import sys
from statistics import median
from time import perf_counter as clock

import torch

from src.data import RESULTS
from src.diagonal import Head, Strip
from src.diagonal_thin import Compact, square
from src.diagonal_thin import decode as thin_decode
from src.edge_data import digest
from src.native import extension

from .common import write
from .diagonal_pilot import compare, pick
from .diagonal_reader import CONFIGS, decode, dense, load, prepare
from .enumeration_reference import tokenizer

DIRECT = ("tile", "shear", "gather", "thin_tile", "thin_shear", "thin_gather", "thin_window")
FIELD = ("factor", "thin_factor")
CANDIDATES = (*DIRECT, *FIELD)
DECISIONS = RESULTS / "diagonal_selection.json"


class HeadCall:
    def __init__(self, m, config, method):
        gap, self.pad = CONFIGS[config]
        self.method = method
        self.thin = method.startswith("thin_")
        self.cls = m
        if self.thin:
            self.operator = Compact(m, gap, method.removeprefix("thin_"))
        elif method != "dense":
            self.operator = Head(m, gap, method)
        self.decode = thin_decode if self.thin else decode

    def __call__(self, cls, ctx, size):
        if self.method == "dense":
            return dense(self.cls, cls, ctx, size)
        return self.operator(cls, ctx, size)

    def complete(self, z):
        if not self.thin:
            return z
        return (*map(square, z[:3]), z[-1])


def choose(rows, size=12, reps=3):
    all_methods = {}
    detail = []
    for key in CONFIGS:
        chosen = {}
        for family, methods in (("direct", DIRECT), ("factor", FIELD)):
            values = {}
            for name in methods:
                part = [r for r in rows if r["config"] == key and r["method"] == name]
                cases = sorted({int(r["case"]) for r in part})
                if len(cases) != size or len(part) != size * reps:
                    raise ValueError("Incomplete pilot")
                times = []
                for i in cases:
                    group = [r for r in part if int(r["case"]) == i]
                    if sorted(int(r["rep"]) for r in group) != list(range(reps)):
                        raise ValueError("Missing or repeated timing")
                    times.append(median(float(r["head"]) for r in group))
                mismatch = sum(int(r["changed"]) for r in part)
                if min(times) <= 0:
                    raise ArithmeticError("Invalid pilot timing")
                values[name] = (mismatch > 0, sum(times))
                detail.append(
                    dict(
                        config=key,
                        family=family,
                        method=name,
                        cases=size,
                        reps=reps,
                        changed=mismatch,
                        total=sum(times),
                        chosen=0,
                    )
                )
            chosen[family] = min(methods, key=values.get)
            for row in detail:
                if row["config"] == key and row["method"] == chosen[family]:
                    row["chosen"] = 1
        all_methods[key] = chosen
    return all_methods, detail


def freeze():
    path = RESULTS / "diagonal_comparison.csv"
    with path.open(newline="") as fp:
        rows = list(csv.DictReader(fp))
    modes, detail = choose(rows)
    write("diagonal_candidates", detail)
    doc = dict(selected=modes, sha256=digest(path))
    DECISIONS.write_text(json.dumps(doc, indent=2) + "\n")
    print(doc, flush=True)


def frozen():
    settings = json.loads(DECISIONS.read_text())
    path = RESULTS / "diagonal_comparison.csv"
    if digest(path) != settings["sha256"]:
        raise ArithmeticError("Modified pilot inputs")
    with path.open(newline="") as fp:
        if choose(list(csv.DictReader(fp)))[0] != settings["selected"]:
            raise ArithmeticError("Selection changed")
    return settings["selected"]


@torch.inference_mode()
def profile(group):
    torch.set_num_threads(1)
    extension("diagonal")
    tok = tokenizer()
    cases = list(pick(group, tok))
    rows = []
    full = group == "profile"
    for key, (gap, pad) in CONFIGS.items():
        m = load(key)
        modes = {t: HeadCall(m, key, t) for t in CANDIDATES}
        for seq, (k, req) in enumerate(cases):
            r = prepare(tok, req)
            r.check(tok, req)
            size = r.length if pad else r.n
            st = Strip(r.n, size, gap)
            cls, ctx = r.encoder(m)
            ref = dense(m, cls, ctx, size)
            original = decode(*ref[2:], r.n)
            if pad and original != r.original(m):
                raise ArithmeticError("Different published example")
            begin = len(rows)
            for rep in range(3 if full else 1):
                slot = (seq + 3 * rep) % len(CANDIDATES)
                names = CANDIDATES[slot:] + CANDIDATES[:slot]
                for order, name in enumerate(names):
                    fn = modes[name]
                    start = clock()
                    out = fn(cls, ctx, size)
                    pairs = fn.decode(*out[2:], r.n)
                    t = clock() - start
                    represented = fn.complete(out)
                    match = compare(ref, represented, st)
                    match["changed"] = int(original != pairs)
                    match["different"] = len(set(map(tuple, original)) ^ set(map(tuple, pairs)))
                    rows.append(
                        dict(
                            config=key,
                            case=k,
                            n=st.n,
                            size=size,
                            rep=rep,
                            order=order,
                            method=name,
                            head=t,
                            **match,
                        )
                    )
                    del out, represented
            block = rows[begin:]
            write("diagonal_comparison" if full else "diagonal_modes_pilot", rows)
            print(
                key,
                k,
                st.n,
                max(r["final"] for r in block),
                sum(r["changed"] for r in block),
                flush=True,
            )
            del ref, cls, ctx
        del modes, m, fn
    if full:
        freeze()
        frozen()


if __name__ == "__main__":
    profile(sys.argv[1])
