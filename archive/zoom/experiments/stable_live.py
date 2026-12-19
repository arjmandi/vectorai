"""Time first replies and complete answers for each plan with and without a cache."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from time import perf_counter

import mlx.core as mx

from src.stable_read import METHODS, compare, plan, serve

from .stable_case import SEALS, device
from .stable_charge import ROLES, TASKS, save, tokens, verify
from .triangle_cases import CACHE, waves

HOME = CACHE / "stable" / "live"


def pack(x):
    return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(x):
    return hashlib.sha256(pack(x)).hexdigest()


def roster():
    rng = random.Random(325609)
    order = random.Random(325610)
    out = []
    for task in TASKS:
        pools = defaultdict(list)
        for c in waves(task):
            if (task, c.row) != ("test1", 45) and c.role in ROLES:
                pools[c.role].append(c)
        for role in ROLES:
            if role in pools:
                pool = pools[role]
                if [x.row for x in pool] != sorted({x.row for x in pool}) or len(pool) not in (
                    75,
                    76,
                ):
                    raise ValueError("Check wave order")
                for i in sorted(rng.sample(range(len(pool)), 2)):
                    methods = list(METHODS)
                    order.shuffle(methods)
                    out.append((pool[i], methods))
    if len(out) != 18 or len({c.name for c, _ in out}) != 18:
        raise ArithmeticError("Wrong number of sessions")
    return out


def execute(net, tok, seqs, method, cold, limit):
    mx.synchronize()
    start = perf_counter()
    requests = plan(seqs, method, cold)
    planning = perf_counter() - start
    cache = None
    replies = []
    for q, r in zip(seqs, requests, strict=True):
        cache, out = serve(net, tok, cache, q, r, limit=limit)
        replies.append(out)
    del cache
    return planning, replies


def session(net, tok, seqs, index, role, order, limit=80):
    records = []
    ids = {}
    if sorted(order) != sorted(METHODS):
        raise ValueError("Invalid comparison order")
    for pos, method in enumerate(order):
        history = {}
        charges = {}
        first_is_cold = not (index + pos) % 2
        for cold in (first_is_cold, not first_is_cold):
            elapsed, outputs = execute(net, tok, seqs, method, cold, limit)
            history[cold] = outputs
            charges[cold] = elapsed
            ids[method, cold] = [x.ids for x in outputs]
            del outputs
        for i, (before, after) in enumerate(zip(history[True], history[False], strict=True)):
            fields = {}
            for name, cold in (("fresh", True), ("reuse", False)):
                fields.update({name + "_" + k: v for k, v in history[cold][i].stats.items()})
                fields[name + "_planner"] = charges[cold] if not i else 0.0
            fields["elements"] = sum(k.size + v.size for k, v in before.kv)
            fields["vocab"] = before.prompt.size
            records.append(
                dict(
                    session=index,
                    role=role,
                    method=method,
                    position=pos,
                    level=i,
                    cold_first=int(first_is_cold),
                    **fields,
                    **compare(before, after),
                )
            )
        del before, after, history
    for row in records:
        i = row["level"]
        for label, cold in (("fresh", True), ("reuse", False)):
            row[label + "_new"] = int(ids[row["method"], cold][i] != ids["existing", True][i])
    return records


def path(i):
    return HOME / f"{i:02d}.json"


def check_rows(rows, seqs, index, role, order, limit=80):
    if len(rows) != 4 * len(order):
        raise ValueError("Missing request")
    for pos, method in enumerate(order):
        for label, cold in (("fresh", True), ("reuse", False)):
            requests = plan(seqs, method, cold)
            for i, req in enumerate(requests):
                r = rows[pos * 4 + i]

                def lookup(k, row=r, tag=label):
                    return row[tag + "_" + k]

                if (
                    r["position"] != pos
                    or r["session"] != index
                    or r["role"] != role
                    or r["method"] != method
                    or r["level"] != i
                    or r["cold_first"] != int((index + pos) % 2 == 0)
                    or lookup("tokens") != req.tokens
                    or lookup("blocks") != len(req.ends)
                    or lookup("positions") != req.length
                    or not 1 <= lookup("generated") <= limit
                    or not 0 < lookup("first") <= lookup("seconds")
                    or lookup("planner") < 0
                    or (i > 0 and lookup("planner") != 0)
                    or lookup("new") not in (0, 1)
                    or r["discrepancy"]
                    != int(any(r[k] for k in ("key", "value", "logits", "changed", "words")))
                    or not 0 <= r["key"] + r["value"] <= r["elements"]
                    or not 0 <= r["logits"] <= r["vocab"]
                    or (
                        not r["changed"]
                        and (
                            r["fresh_new"] != r["reuse_new"]
                            or r["fresh_generated"] != r["reuse_generated"]
                        )
                    )
                ):
                    raise ValueError("Changed inputs or incomplete measurements")


def summary(items):
    def total(v, field):
        return sum(row[field] for row in v)

    def clock(v, tag, kind):
        return total(v, tag + "_" + kind) + total(v, tag + "_planner")

    for role in (*ROLES, "all"):
        data = [r for r in items if role == "all" or r["role"] == role]
        for method in METHODS:
            v = [r for r in data if r["method"] == method]
            if not v:
                continue
            fields = {}
            for tag in ("fresh", "reuse"):
                for k in ("tokens", "blocks", "generated", "planner", "new"):
                    fields[tag + "_" + k] = total(v, tag + "_" + k)
                for k in ("first", "seconds"):
                    fields[tag + "_" + k] = clock(v, tag, k)
            for k in (
                "changed",
                "words",
                "discrepancy",
                "key",
                "value",
                "elements",
                "changed_layers",
                "logits",
                "vocab",
            ):
                fields[k] = total(v, k)
            for k in ("key", "value", "logits"):
                fields[k + "_cases"] = sum(r[k] > 0 for r in v)
            for comparison in ("existing", "uniform", "planned", "flexible"):
                ref = [r for r in data if r["method"] == comparison]
                fields[comparison + "_ratio"] = (
                    clock(ref, "reuse", "seconds") / fields["reuse_seconds"]
                )
                wins = 0
                for j in sorted({r["session"] for r in v}):

                    def cost(rows, idx=j):
                        return clock([r for r in rows if r["session"] == idx], "reuse", "seconds")

                    wins += int(cost(v) < cost(ref))
                fields[comparison + "_wins"] = wins
            yield dict(role=role, method=method, n=len(v), **fields)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=int, default=0)
    args = parser.parse_args()
    verify(*SEALS, "STABLE-CASE", "STABLE-LIVE-CODE")
    cohort = roster()
    if not 0 <= args.resume <= len(cohort):
        raise ValueError("Wrong resume point")
    net, tok = device()
    HOME.mkdir(parents=True, exist_ok=True)
    records = []
    inventory = []
    for i, (chain, order) in enumerate(cohort):
        seqs = tokens(tok, chain)
        header = dict(
            questions=digest(seqs), role=chain.role, name=chain.name, order=order, index=i
        )
        file = path(i)
        if i >= args.resume:
            if file.exists():
                raise FileExistsError("Use a fresh destination or resume after complete records")
            start = perf_counter()
            rows = session(net, tok, seqs, i, chain.role, order)
            check_rows(rows, seqs, i, chain.role, order)
            item = dict(**header, rows=rows)
            data = pack(dict(item=item, receipt=digest(item)))
            file.with_suffix(".part").write_bytes(data)
            file.with_suffix(".part").replace(file)
            print("finished", i + 1, chain.role, round(perf_counter() - start, 3), flush=True)
        record = json.loads(file.read_bytes())
        item = record["item"]
        if record["receipt"] != digest(item) or any(item[k] != v for k, v in header.items()):
            raise ArithmeticError("Missing record or wrong cohort")
        check_rows(item["rows"], seqs, i, chain.role, order)
        records.extend(item["rows"])
        inventory.append(dict(session=i, role=chain.role, digest=record["receipt"]))
    if len(records) != 288:
        raise ArithmeticError("Incomplete panel")
    save("live_sessions", inventory)
    save("live_timing", records)
    save("live_summary", list(summary(records)))


if __name__ == "__main__":
    main()
