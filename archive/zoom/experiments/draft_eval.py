"""Replay strict source records under policies selected on development only."""

import argparse
import json
import time
import zlib
from collections import defaultdict

import numpy as np

from src.accounts import WORDS
from src.record import NAMES as LEVELS4
from src.record import Record, digest
from src.scope import cues

from .accounts_data import CAPS, HOME, LEVELS, books, inputs, refs
from .accounts_eval import summarize
from .accounts_metrics import calc
from .common import write
from .draft_fit import NAMES, Source, basis, combine, dest, drafts
from .lexsum_eval import NUM
from .phrase_eval import outcome
from .phrase_policy import estimates

PRIMARY = "two_run"
SCHEMES = (*NAMES, "run", "only", "best")
BASE = ("direct_same", "direct_all2", "graph_strict", "graph_all2", "predict3")


def choice(doc, z, d, policy, arm, seed):
    free = arm.endswith("_free")
    locked = arm != "unrestricted"
    shuffled = arm == "shuffled"
    single = arm.startswith("one_")
    method = (
        arm.split("_", 1)[1].removesuffix("_free") if arm.startswith(("one_", "two_")) else "run"
    )
    plan = []
    timings = []
    for j in range(len(d)):
        t0 = time.perf_counter()
        i = 1 if single else j
        cfg = policy[j, i][method]
        sequence = WORDS.findall(d[i].lower())
        if shuffled:
            sequence = np.random.default_rng(seed + 121 * j).permutation(sequence).tolist()
        proposal = basis(cfg["law"], sequence, doc, j)
        val = combine(z, proposal, j, cfg)
        ready = time.perf_counter()
        selected = doc.solve(val, cfg, j, () if free or j == 0 else plan[0], locked)
        timings.append([ready - t0, time.perf_counter() - ready])
        plan.append(selected)
    return plan, timings


def serialize(doc, path, views):
    # Four possibly coincident levels. Every release is an indivisible set.
    n = int(doc.words.sum())
    a, b = map(set, path)
    ends = doc.words.cumsum()
    ids = np.repeat(np.arange(len(ends)), doc.words)
    mask = np.zeros(n, bool)
    mask[list(b)] = True
    whole = np.isin(ids, np.unique(ids[mask]))
    rank = np.zeros(n, int)
    level = 0
    stops = []
    for use in (sorted(a), sorted(b), np.flatnonzero(whole), np.arange(n)):
        fresh = np.array(use, int)
        fresh = fresh[rank[fresh] == 0]
        if len(fresh):
            level += 1
            rank[fresh] = level
        stops.append(level)
    when = time.perf_counter_ns()
    rec = Record(
        doc.body,
        "",
        rank.tolist(),
        stops,
        ends.tolist(),
        np.flatnonzero(cues(doc.body.split())).tolist(),
        dict(edition=digest(doc.body.encode()), writer="two_run"),
    )
    blob = rec.pack()
    encoded = time.perf_counter_ns()
    back = Record.unpack(blob)
    loaded = time.perf_counter_ns()
    out = [back.open(level=k) for k in LEVELS4]
    ready = time.perf_counter_ns()
    back.verify(doc.body)
    for r in out:
        assert all(w["text"] == doc.body[w["start"] : w["end"]] for w in r["parts"])
    for j in range(2):
        text = " ".join(x["text"] for x in out[j]["parts"])
        assert text.split() == views[j].split()
    return [
        len(blob),
        len(doc.body.encode()),
        len(zlib.compress(doc.body.encode(), 9)),
        (encoded - when) * 1.0e-6,
        (loaded - encoded) * 1.0e-6,
        (ready - loaded) * 1.0e-6,
    ]


def generated(body, draft, ref):
    rows = []
    for j, s in enumerate(draft):
        metrics = calc(s, ref[j]) if ref[j] else [np.nan] * 12
        rows.append(metrics + [len(s.split()), 0, 0, int(not s), 0, 0, 0])
    return np.array(rows, float)


def report(split="test", preview=False, only_tiny=False):
    mode = "pilot" if preview else "tiny" if only_tiny else split
    name = "draft_" + mode
    docs = books(split)
    yhat = estimates(split, "graph")
    truth = refs(split)
    originals = inputs()[0][split]
    scope = json.loads((HOME / f"scope-{split}.json").read_bytes())
    core = json.loads((HOME / f"cores-{split}.json").read_bytes())
    if only_tiny:
        raw = [drafts(split, "tiny")]
        policy = {(0, 0): json.loads(dest(0, "tiny").read_bytes())}
    else:
        raw = [drafts(split, level, additional=not preview, partial=preview) for level in LEVELS]
        policy = {(0, 0): json.loads(dest(0, "tiny").read_bytes())}
        for j in (0, 1):
            policy[j, 1] = (
                json.loads(dest(j, "short").read_bytes()) if not preview else policy[0, 0]
            )
    use = sorted(set.intersection(*(set(v) for v in raw)))
    if preview:
        use = use[:12]
    if not preview:
        assert use == [i for i, t in enumerate(truth) if t[int(not only_tiny)]]
    methods = ["two_" + m for m in SCHEMES]
    methods += ["unrestricted", "shuffled"]
    if not only_tiny:
        methods += ["two_run_free", "one_run", "one_best", "one_longest", "one_overlap", "one_only"]
    scoring = defaultdict(list)
    cost = defaultdict(list)
    stats = defaultdict(list)
    storage = []
    source = []
    aims = []
    start = time.perf_counter()
    for pos, i in enumerate(use):
        doc = docs[i]
        ref = truth[i] if not only_tiny else (truth[i][0], "")
        h = Source.build(doc)
        d = [r[i]["text"] for r in raw]
        plans = {k: scope[i][k] for k in BASE if k in scope[i]}
        plans["predict3"] = core[i]["predict3"]
        for k in methods:
            path, t = choice(h, yhat[i], d, policy, k, 81175 + i)
            cost[k].append(t)
            if only_tiny:
                path.append(path[0])
            plans[k] = path
        scores, notes, text = outcome(doc, plans, ref)
        for k in methods:
            if k != "unrestricted":
                assert not notes[k][:, 3].any()
        if not only_tiny:
            storage.append(serialize(doc, plans[PRIMARY], text[PRIMARY]))
        for k, s in scores.items():
            scoring[k].append(s)
            stats[k].append(notes[k])
            for j in range(len(d)):
                assert not set(NUM.findall(text[k][j])) - set(NUM.findall(doc.body))
        for k, views in [
            ("released", d),
            ("clipped", [" ".join(v.split()[: CAPS[j]]) for j, v in enumerate(d)]),
        ]:
            if only_tiny:
                views = [views[0], ""]
            text[k] = views
            scoring[k].append(generated(originals[i][0], views, ref))
        source.append(text)
        aims.append(ref)
        if pos % 32 == 0:
            print(name, pos, len(use), round(time.perf_counter() - start, 1), flush=True)
    data = {k: np.asarray(v) for k, v in scoring.items()}
    for k in ("released", "clipped"):
        # Nonextractive outputs have no defined source address or retention count.
        data[k][:, :, 13:15] = np.nan
        data[k][:, :, 16:] = np.nan
    if preview:
        print("checked", len(use), len(methods), np.sum(storage, 0))
        return
    if only_tiny:
        report_tiny(name, data)
        return
    # Compute appearance counts for source runs only. The shared reporting helper
    # compares loss of original words on the paired subset. Exclude these columns
    # for free prose from final tables and any resampled contrasts.
    for k in ("released", "clipped"):
        data[k] = np.nan_to_num(data[k], nan=0.0)
        # Restore missing tiny scores for the unpaired rows.
        data[k][[not t[0] for t in aims], 0, :12] = np.nan
    focus = [PRIMARY, "one_run", "two_best", "one_best", "two_overlap", "released"]
    summarize(data, name, focus, list(data))
    import pandas as pd

    from src.data import RESULTS

    f = RESULTS / (name + ".csv")
    frame = pd.read_csv(f)
    frame.loc[
        frame.method.isin(("released", "clipped")), ["runs", "units", "lost", "erased", "union"]
    ] = np.nan
    frame.to_csv(f, index=False)
    g = RESULTS / (name + "_diff.csv")
    v = pd.read_csv(g)
    omit = v.metric.isin(("lost", "union")) & (
        v.method.isin(("released", "clipped")) | v.baseline.isin(("released", "clipped"))
    )
    v.loc[~omit].to_csv(g, index=False)
    fields = [
        "opened",
        "expanded_L",
        "min_fragment",
        "omitted_cue",
        "near",
        "number",
        "over_cap",
        "whole",
    ]
    rows = []
    for k, u in stats.items():
        for j, level in enumerate(LEVELS):
            mask = np.asarray([bool(v[j]) for v in aims])
            mat = np.asarray(u)[mask, j]
            rows.append(
                dict(
                    method=k, level=level, n=len(mat), **dict(zip(fields, mat.mean(0), strict=True))
                )
            )
    write(name + "_diagnostics", rows)
    rows = []
    for k, items in cost.items():
        a = np.array(items)
        rows.append(
            dict(
                method=k,
                n=len(a),
                align=a[:, :, 0].sum(),
                select=a[:, :, 1].sum(),
                seconds=a.sum(),
                median_ms=np.median(a.sum((1, 2))) * 1.0e3,
            )
        )
    write(name + "_time", rows)
    films = []
    for k in ("tiny", "short"):
        dd = raw[int(k == "short")]
        films.append(
            dict(
                model=k,
                n=len(dd),
                seconds=sum(row["seconds"] for row in dd.values()),
                loads=2 if k == "tiny" else 1,
            )
        )
    write(name + "_generators", films)
    fields = ["record_bytes", "source_bytes", "compressed", "pack_ms", "load_ms", "read_four_ms"]
    write(
        name + "_archive",
        [dict(n=len(storage), **dict(zip(fields, np.sum(storage, 0), strict=True)))],
    )
    if split != "test":
        return
    previous = json.loads((HOME / "accounts_texts.json").read_bytes())
    assert len(previous["arms"]) == 12 and len(previous["output"]) == len(use)
    assert previous["target"] == [list(t) for t in aims]
    packed = dict(
        arms=previous["arms"] + list(data),
        target=aims,
        output=[previous["output"][i] + [src[k] for k in data] for i, src in enumerate(source)],
    )
    (HOME / (name + "_texts.json")).write_text(json.dumps(packed))


def report_tiny(name, data):
    rows = []
    changes = []
    from .common import bootstrap

    for k, v in data.items():
        a = v[:, 0]
        rows.append(
            dict(
                method=k,
                n=len(a),
                rougeL=a[:, 2].mean(),
                stemL=a[:, 5].mean(),
                words=a[:, 12].mean(),
                runs=a[:, 13].mean(),
            )
        )
        for b in (PRIMARY, "two_best", "two_overlap"):
            if k == b:
                continue
            d = data[b][:, 0, 2] - a[:, 2]
            delta, lo, hi = bootstrap(d, np.arange(len(a)), n=3000)
            changes.append(dict(method=b, control=k, delta=delta, lo=lo, hi=hi))
    write(name, rows)
    write(name + "_diff", changes)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("pilot", "tiny", "dev", "test"))
    a = p.parse_args()
    report("dev" if a.job in ("dev", "pilot") else "test", a.job == "pilot", a.job == "tiny")
