"""Full book arrival plans. No ground truth is needed for any order or counter."""

import argparse
from itertools import chain
from time import perf_counter as clock

import numpy as np
import pandas as pd
from tokenizers import Tokenizer

from src.data import RESULTS, ROOT
from src.prefix_order import Reveals, prefix
from src.turns import CLOSE, INSTRUCTION, OPEN, SINGLE, formatted, passage, prompt, sequence, unfold

from .common import write
from .hop_data import titles
from .race_data import HOME, Volume
from .race_panel import display
from .volume_data import full

FOLDER = HOME / "service"


def tokenizer():
    t = Tokenizer.from_file(str(ROOT.parent / "bookfield/tmp/qwen/tokenizer.json"))
    t.no_padding()
    t.no_truncation()
    return t


def code(t, s):
    return tuple(t.encode(s, add_special_tokens=False).ids)


def saved(j):
    plan = (
        pd.read_csv(RESULTS / f"race_live_{'pilot' if j == 16 else 'test'}_plan.csv")
        .set_index("role")
        .method
    )
    with np.load(FOLDER / f"served-{j}.npz") as z:
        ids = z["ids"]
        if ids.shape[1] != 512:
            raise ValueError("Invalid proposal inventory")
        masks = {
            (r, m): np.unpackbits(z[plan[r] + "|" + m], axis=2).astype(bool)
            for r in (*SINGLE, "small")
            for m in ("single", "nested")
        }
        if any(
            s.shape != (len(ids), 1 if m == "single" else 4, 512) for (_, m), s in masks.items()
        ):
            raise ValueError("Wrong number of decisions")
    return ids, masks


def prior(j):
    from src.reading_budget import log_wait

    v = Volume(j)
    w = v.words[v.ids]
    y = v.prior - log_wait(w, 1024.0)
    return v.ids, {("prior", m): display(y, w, m) for m in ("single", "nested")}


def timing(f, *args):
    t0 = clock()
    a = f(*args)
    return a, clock() - t0


def statistics(rows, cost, scope):
    n = len(rows)
    q = Reveals(rows, cost)
    raw = q.natural()
    popular = q.natural(True)
    long = q.natural(True, True)
    base = sum(q.price(s) * (len(r) - i) for r in rows for i, s in enumerate(r))
    canonical = [tuple(sorted(s)) for p, r in zip(raw, rows, strict=True) for s in sequence(p, r)]
    source = sum(q.price(b[: prefix(a, b)]) for a, b in zip(canonical, canonical[1:], strict=False))
    solution, fixedtime = timing(q.consecutive)
    relaxed, reordertime = timing(q.movable)
    freq = q.sorted_gain(popular)
    longcost = q.sorted_gain(long)
    plain = q.sorted_gain(raw)
    greedy, greedytime = timing(q.movable, 0)
    # A release at the final level only, removing every order constraint.
    flat = Reveals([(s,) for s in q.sets], cost)
    free, flatcost = timing(flat.movable)
    assert q.base <= base and relaxed.upper <= free.upper
    assert relaxed.upper >= max(solution.saved, plain, freq, longcost, greedy.saved)
    return dict(
        n=n,
        scope=scope,
        cold=base,
        source=base - source,
        longest=q.base,
        arrival=q.base - q.gain(raw),
        common=q.base - q.gain(popular),
        common_weighted=q.base - q.gain(long),
        interval=q.base - solution.saved,
        boundary=q.base - solution.upper,
        sorted=q.base - plain,
        frequency=q.base - freq,
        weighted=q.base - longcost,
        greedy=q.base - greedy.saved,
        movable=q.base - relaxed.saved,
        certified=int(relaxed.exact),
        forest=q.base - relaxed.upper,
        free=q.base - free.saved,
        free_exact=int(free.exact),
        free_bound=q.base - free.upper,
        interval_seconds=fixedtime,
        movable_seconds=reordertime,
        greedy_seconds=greedytime,
        free_seconds=flatcost,
    )


class Code:
    def __init__(self, x, t):
        self.x = x
        self.t = t
        self.library = [passage(i, row) for i, row in enumerate(x["docs"])]
        ids = t.encode_batch(self.library, add_special_tokens=False)
        self.tokens = [tuple(v.ids) for v in ids]
        self.cost = list(map(len, self.tokens))
        self.top = code(t, OPEN + INSTRUCTION)
        self.ends = [code(t, "Question. " + q.strip() + CLOSE) for q in x["questions"]]

    def inputs(self, r, path, question, verify=False):
        for sites in sequence(path, r):
            ids = (
                self.top
                + tuple(chain.from_iterable(self.tokens[k] for k in sites))
                + self.ends[question]
            )
            if verify:
                raw = prompt(self.x["questions"][question], [self.library[k] for k in sites])
                if ids != code(self.t, formatted(raw)):
                    raise ValueError("Incompatible token boundary")
            yield ids

    def metered(self, rows, check=False):
        q = Reveals(rows, self.cost)
        optimized = q.consecutive().paths
        records = []
        for style in ("source", "arrival", "interval"):
            paths = optimized if style == "interval" else q.natural()
            # Retain exactly one token path, removing generated output and at
            # least the last input token for a repeated identical request.
            prev = ()
            raw = fresh = within = between = 0
            longest = 0
            for i, (r, p) in enumerate(zip(rows, paths, strict=True)):
                points = list(self.inputs(r, p, i, check and style == "arrival"))
                if style == "source":
                    points = [
                        self.top
                        + tuple(chain.from_iterable(self.tokens[k] for k in sorted(s)))
                        + self.ends[i]
                        for s in sequence(p, r)
                    ]
                for k, ids in enumerate(points):
                    hit = min(len(ids) - 1, prefix(prev, ids))
                    fresh += len(ids) - hit
                    raw += len(ids)
                    between += hit if k == 0 else 0
                    within += hit if k > 0 else 0
                    prev = ids
                longest += len(prev)
            assert raw == fresh + within + between
            records.append(
                dict(
                    style=style,
                    n=len(rows),
                    raw=raw,
                    fresh=fresh,
                    within=within,
                    between=between,
                    longest=longest,
                )
            )
        return records


def aggregate(out):
    x = pd.DataFrame(out)
    measures = list(x.columns[x.columns.get_loc("cold") :])
    y = x.groupby(["role", "scope"], as_index=False)[["n", *measures]].sum()
    y["groups"] = x.groupby(["role", "scope"]).size().to_numpy()
    y["cross"] = 1.0 - y.interval / y.longest
    y["extra"] = 1.0 - y.interval / y.arrival
    y["free_gap"] = 1.0 - y.free_bound / y.longest
    y["max_shift"] = 1.0 - y.forest / y.longest
    y["movable_gain"] = 1.0 - y.movable / y.longest
    y["vs_source"] = y.source / y.interval
    y["full"] = y.cold / y.interval
    return y


def main(part):
    jlist = [16] if part in ("smoke", "pilot") else titles("test")
    demo = part in ("smoke", "prior")
    t = tokenizer()
    out = []
    live = []
    for j in jlist:
        start = clock()
        ids, masks = prior(j) if demo else saved(j)
        reader = Code(full(j), t)
        for (role, m), select in masks.items():
            if m != "nested":
                continue
            rows = unfold(ids, select)
            scopes = [(0, "book", rows)] + [
                (s, "block", rows[s : s + 32]) for s in range(0, len(ids), 32)
            ]
            for s, scope, items in scopes:
                data = statistics(items, reader.cost, scope)
                out.append(dict(book=j, start=s, role=role, **data))
            for v in reader.metered(rows, check=part in ("smoke", "pilot")):
                live.append(dict(book=j, role=role, **v))
        print(j, len(ids), len(out), round(clock() - start, 3), flush=True)
    tag = "turn_cache_" + part
    write(tag + "_groups", out)
    write(tag + "_tokens", live)
    summary = aggregate(out)
    write(tag, summary.to_dict("records"))
    print(
        summary[
            ["role", "scope", "n", "cross", "extra", "max_shift", "free_gap", "vs_source", "full"]
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("smoke", "prior", "pilot", "test"))
    main(p.parse_args().part)
