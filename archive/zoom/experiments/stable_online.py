"""Charge the actual two-request scheduler and compare each answer with a fresh model."""

import argparse
import json
import random
from time import perf_counter

import mlx.core as mx

from src.prefix_order import prefix
from src.stable_read import CAP, Request, compare, plan, serve
from src.stable_tail import Threshold

from .stable_case import SEALS, device
from .stable_charge import ROLES, save, tokens, verify
from .stable_live import HOME as ORIGINAL
from .stable_live import digest, pack, roster

HOME = ORIGINAL.parent / "online"
METHODS = ("fresh", "existing", "uniform", "online")


def schedule(previous, current, method):
    """No future view or output words are an input."""
    n = len(current)
    if method == "online":
        z = Threshold().next(previous, current)
        return Request(z.keep, z.ends, "auto")
    if method == "fresh":
        k = 0
    elif method in ("existing", "uniform"):
        k = min(prefix(previous, current), n - 1)
        if method == "uniform":
            k = min(k, len(previous) - 1) if previous else 0
            k = k // CAP * CAP
    else:
        raise ValueError("Unknown rule")
    return Request(k, (*range(k + CAP, n, CAP), n), "safe" if method == "uniform" else "auto")


def order():
    rng = random.Random(325613)
    for chain, _ in roster():
        methods = list(METHODS)
        rng.shuffle(methods)
        yield chain, methods


def session(net, tok, seqs, index, role, methods, limit=80):
    if sorted(methods) != sorted(METHODS):
        raise ValueError("Wrong service roster")
    items, clocks = {}, {}
    for method in methods:
        cache = None
        previous = ()
        for i, current in enumerate(seqs):
            mx.synchronize()
            start = perf_counter()
            q = schedule(previous, current, method)
            clocks[method, i] = perf_counter() - start
            cache, reply = serve(net, tok, cache, current, q, limit=limit)
            items[method, i] = reply
            previous = current
        del cache
    rows = []
    for j, method in enumerate(methods):
        for i in range(len(seqs)):
            cold = items["fresh", i]
            trial = items[method, i]
            rows.append(
                dict(
                    session=index,
                    role=role,
                    method=method,
                    slot=j,
                    level=i,
                    elements=sum(k.size + v.size for k, v in cold.kv),
                    vocab=cold.prompt.size,
                    planner=clocks[method, i],
                    **trial.stats,
                    **compare(cold, trial),
                )
            )
    return rows


def check(rows, seqs, index, role, methods, limit=80):
    if len(rows) != len(seqs) * len(METHODS) or sorted(methods) != sorted(METHODS):
        raise ValueError("Incorrect comparison panel")
    for pos, name in enumerate(methods):
        if name == "online":
            expected = []
            prior = ()
            for prompt in seqs:
                q = Threshold().next(prior, prompt)
                expected.append(Request(q.keep, q.ends, "auto"))
                prior = prompt
        else:
            expected = plan(seqs, "existing" if name == "fresh" else name, name == "fresh")
        base = methods.index("fresh") * len(seqs)
        for i, req in enumerate(expected):
            r = rows[pos * len(seqs) + i]
            original = rows[base + i]
            if (
                r["session"] != index
                or r["role"] != role
                or r["slot"] != pos
                or r["level"] != i
                or r["method"] != name
                or r["tokens"] != req.tokens
                or r["positions"] != req.length
                or r["blocks"] != len(req.ends)
                or not 1 <= r["generated"] <= limit
                or not 0 < r["first"] <= r["seconds"]
                or r["planner"] < 0
                or r["discrepancy"]
                != int(any(r[k] for k in ("key", "value", "logits", "changed", "words")))
                or not 0 <= r["key"] + r["value"] <= r["elements"]
                or not 0 <= r["logits"] <= r["vocab"]
                or (not r["changed"] and r["generated"] != original["generated"])
                or (name == "fresh" and r["discrepancy"])
            ):
                raise ValueError("Incorrect schedule, count, timing or output check")


def summary(rows):
    for role in (*ROLES, "all"):
        data = [r for r in rows if role == "all" or r["role"] == role]
        if not data:
            continue

        def total(s, k):
            return sum(r[k] for r in s)

        def elapsed(s):
            return total(s, "planner") + total(s, "seconds")

        for method in METHODS:
            selected = [r for r in data if r["method"] == method]
            stats = {
                k: total(selected, k)
                for k in (
                    "tokens",
                    "blocks",
                    "positions",
                    "generated",
                    "planner",
                    "key",
                    "value",
                    "changed_layers",
                    "logits",
                    "changed",
                    "words",
                    "discrepancy",
                    "elements",
                    "vocab",
                )
            }
            for k in ("key", "value", "logits"):
                stats[k + "_cases"] = sum(v[k] > 0 for v in selected)
            stats["first"] = total(selected, "first") + stats["planner"]
            stats["seconds"] = elapsed(selected)
            for tag in METHODS:
                other = [r for r in data if r["method"] == tag]
                stats[tag + "_ratio"] = elapsed(other) / elapsed(selected)
                wins = 0
                for i in {s["session"] for s in other}:
                    mine = elapsed([s for s in selected if s["session"] == i])
                    compare_with = elapsed([s for s in other if s["session"] == i])
                    wins += int(mine < compare_with)
                stats[tag + "_wins"] = wins
            yield dict(role=role, method=method, n=len(selected), **stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=int, default=0)
    args = parser.parse_args()
    verify(
        *SEALS,
        "STABLE-CASE",
        "STABLE-TAIL",
        "STABLE-TAIL-CODE",
        "STABLE-LIVE",
        "STABLE-LIVE-CODE",
        "STABLE-ONLINE-PLAN",
        "STABLE-ONLINE-COST",
        "STABLE-ONLINE-CODE",
    )
    if args.resume not in range(19):
        raise ValueError("Wrong resume point")
    net, tok = device()
    HOME.mkdir(parents=True, exist_ok=True)
    records, inventory = [], []
    for i, (chain, methods) in enumerate(order()):
        seqs = tokens(tok, chain)
        header = dict(
            questions=digest(seqs), role=chain.role, name=chain.name, order=methods, index=i
        )
        file = HOME / f"{i:02d}.json"
        if i >= args.resume:
            if file.exists():
                raise FileExistsError("Resume after finished sessions or use a clean directory")
            start = perf_counter()
            rows = session(net, tok, seqs, i, chain.role, methods)
            check(rows, seqs, i, chain.role, methods)
            entry = dict(**header, rows=rows)
            data = pack(dict(item=entry, receipt=digest(entry)))
            file.with_suffix(".part").write_bytes(data)
            file.with_suffix(".part").replace(file)
            print("finished", i + 1, chain.role, round(perf_counter() - start, 3), flush=True)
        record = json.loads(file.read_bytes())
        entry = record["item"]
        if record["receipt"] != digest(entry) or any(entry[k] != v for k, v in header.items()):
            raise ArithmeticError("Modified or absent receipt")
        check(entry["rows"], seqs, i, chain.role, methods)
        records.extend(entry["rows"])
        inventory.append(dict(session=i, role=chain.role, digest=record["receipt"]))
    if len(records) != 288:
        raise ArithmeticError("Incomplete panel")
    save("online_sessions", inventory)
    save("online_timing", records)
    save("online_summary", list(summary(records)))


if __name__ == "__main__":
    main()
