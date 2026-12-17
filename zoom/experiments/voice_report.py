"""Reproduce the book-scored evaluation of both display orders from public numeric records."""

import json
import sys
from itertools import product

import numpy as np

from src.portrait import CAPS, ensure
from src.velocity_store import check_seals
from src.voice_menu import select

from .common import write
from .distinction_report import KEYS, SCORE, index, read, summarize
from .reader_replay import compare, records
from .voice_write import CHOICE, menu, old_names


def tables(split):
    prefix = "voice_" + split + "_"
    opts = menu(split)
    previous = old_names(split)
    names = (*previous, *opts)
    charges = {
        (t["book"], t["method"], int(t["slot"]), int(t["chapter"])): t
        for t in read(prefix + "contract")
    }
    old = {index(t): t for t in read("distinction_" + split + "_grades") if t["method"] in previous}
    stream = iter(read(prefix + "grades"))
    blocks = []
    audit = []
    logs = []
    route = []
    for cost in records(prefix + "cost"):
        bid = cost["book"]
        n = int(cost["chapters"])
        ensure(int(cost["policies"]) == len(opts))
        data = np.zeros((n, len(names), 3, len(KEYS)))
        counts = np.zeros(n, int)
        for k, name in enumerate(names):
            gaps = {t: [] for t in SCORE}
            for tier, j in product(range(3), range(n)):
                r = next(stream)
                key = bid, name, tier, j + 1
                ensure(index(r) == key and r["split"] == split and int(r["n"]) == n)
                c = charges.pop(key)
                ensure(
                    c["split"] == split
                    and int(c["lexical"]) == int(r["units"])
                    and all(c[v] == r[v] for v in ("words", "runs", "dropped", "common"))
                )
                ensure(
                    0 <= int(r["common"]) <= int(r["words"]) <= CAPS[tier]
                    and 0 <= int(r["runs"]) <= int(r["words"])
                )
                if int(r["dropped"]):
                    ensure(tier and opts[name].restart)
                ensure(counts[j] in (0, int(r["references"])) and int(r["references"]) >= 1)
                counts[j] = int(r["references"])
                data[j, k, tier] = [float(r[t]) for t in KEYS]
                if name in previous:
                    baseline = old.pop(key)
                    for t in SCORE:
                        gaps[t].append(abs(float(baseline[t]) - float(r[t])))
                    ensure(
                        all(
                            float(baseline[t]) == float(r[t])
                            for t in ("words", "runs", "lexical", "rr", "rougeL")
                        )
                    )
            if name in previous:
                audit.extend(
                    dict(
                        split=split,
                        book=bid,
                        method=name,
                        measure=t,
                        observations=len(v),
                        maximum=max(v),
                        changed=sum(float(a) > 0 for a in v),
                    )
                    for t, v in gaps.items()
                )
            for tier, cap in enumerate(CAPS):
                v = data[:, k, tier]
                mean = v.mean(0)
                logs.append(
                    dict(
                        split=split,
                        book=bid,
                        method=name,
                        slot=tier,
                        cap=cap,
                        chapters=n,
                        references=int(counts.sum()),
                        **dict(zip(KEYS, mean, strict=True)),
                    )
                )
                route.append(
                    dict(
                        split=split,
                        book=bid,
                        method=name,
                        slot=tier,
                        words=int(v[:, KEYS.index("words")].sum()),
                        dropped=int(v[:, KEYS.index("dropped")].sum()),
                        losses=int((v[:, KEYS.index("dropped")] > 0).sum()),
                        longest=int(v[:, KEYS.index("runs")].max()),
                    )
                )
        ensure(
            np.isfinite(data).all()
            and (data[:, :, :, :4] >= 0).all()
            and (data[:, :, :, :4] <= 1 + 1e-10).all()
        )
        blocks.append(data)
    ensure(not charges and not old and next(stream, None) is None)
    meta = dict(
        split=split,
        books=len(blocks),
        chapters=sum(len(a) for a in blocks),
        references=sum(
            v["references"] for v in logs if v["method"] == "specialist" and v["slot"] == 0
        ),
    )
    ensure(
        (meta["books"], meta["chapters"], meta["references"])
        == ((19, 511, 1312) if split == "val" else (15, 467, 949))
    )
    return names, blocks, meta, dict(books=logs, audit=audit, retention=route)


def analyze(names, blocks, meta, selection=None, count=10000):
    if selection is None:
        mean = np.mean([x.mean(axis=(0, 2)) for x in blocks], axis=0)
        pair = select(
            {k: dict(zip(KEYS, v, strict=True)) for k, v in zip(names, mean, strict=True)}
        )
    else:
        pair = (selection["main"], selection["control"])
    settings, out = summarize(names, blocks, meta, pair, count)
    main, control = pair
    gates = []
    for other in (control, "prior_joint_50", "effect_joint_50", "specialist"):
        for t in ("top", "rougeL", "lexical", "cosine"):
            delta = {
                v["slot"]: v for v in out["contrasts"] if v["other"] == other and v["measure"] == t
            }
            ensure(set(delta) == {-1, 0, 1, 2})
            minimum = min(delta[k]["delta"] for k in range(3))
            mean = delta[-1]
            gates.append(
                dict(
                    **meta,
                    method=main,
                    other=other,
                    measure=t,
                    minimum=minimum,
                    average=mean["delta"],
                    low=mean["low"],
                    high=mean["high"],
                    passed=int(minimum > 0 and mean["low"] > 0),
                )
            )
    out["direct"] = gates
    return settings, out


def check_cost(split):
    events = records("voice_" + split + "_rounds")
    ids = set()
    expected = {
        (v["book"], k, s)
        for v in records("voice_" + split + "_cost")
        for k in menu(split)
        for s in range(3)
    }
    labels = menu(split)
    for v in events:
        key = (v["book"], v["method"], int(v["slot"]))
        rule = labels[key[1]]
        ensure(key in expected and key not in ids and split == v["split"])
        ids.add(key)
        ensure(
            0 <= int(v["different"]) <= int(v["changes"])
            and float(v["seconds"]) > 0
            and 0 <= float(v["error"]) < 2e-8
            and 0 <= float(v["violation"]) < 1e-7
        )
        if rule.kind in ("balance", "slope"):
            ensure(float(v["lower"]) - 1e-6 <= float(v["net"]) <= float(v["upper"]) + 1e-6)
            ensure(
                int(v["rounds"]) == sum(int(v[k]) for k in ("positive", "negative", "uncertain"))
            )
    ensure(ids == expected)


def main(split, export=False):
    check_seals(
        "VOICE-PLAN",
        "VOICE-MENU",
        "VOICE-BALANCE",
        "VOICE-WRITER",
        "VOICE-JUDGE",
        "VOICE-ANALYSIS",
        "VOICE-" + split.upper() + "-POSITIONS",
        "VOICE-" + split.upper() + "-GRADES",
        "DISTINCTION-" + split.upper() + "-GRADES",
    )
    check_cost(split)
    names, blocks, meta, out = tables(split)
    settings, data = analyze(
        names, blocks, meta, None if split == "val" else json.loads(CHOICE.read_bytes())
    )
    if export and split == "val":
        ensure(not CHOICE.exists() or settings == json.loads(CHOICE.read_bytes()))
        CHOICE.write_text(json.dumps(settings, indent=2) + "\n")
    ensure(settings == json.loads(CHOICE.read_bytes()))
    print(split, settings, flush=True)
    for suffix, rows in {**out, **data}.items():
        name = "voice_" + split + "_" + suffix
        if export:
            write(name, rows)
        print(name, compare(records(name), rows), flush=True)


if __name__ == "__main__":
    ensure(sys.argv[1:] in (["val"], ["test"], ["val", "export"], ["test", "export"]))
    main(sys.argv[1], len(sys.argv) == 3)
