"""Run independent, pre-priced requests in the pinned generator environment."""

import argparse
import csv
import hashlib
import json

from src.finish_contract import PRIMARY, SECONDARY, WAVES, tag, validate
from src.turns import formatted

from .turn_generate import BASE, ROOT, audit, load_work, run


def table(stage, name):
    with (ROOT / "results" / f"finish_{stage}_{name}.csv").open() as f:
        yield from csv.DictReader(f)


def queue(stage, family, waves=()):
    members = ("base", "extra") if family == "all" else (family,)
    manifest = list(table(stage, "manifest"))
    total = sum(int(a["calls"]) for a in manifest if a["family"] == "base")
    n = 8 if stage == "pilot" else 1366
    if total != n * len(PRIMARY):
        raise ValueError("Incomplete primary panel")
    slots = {}
    seen = set()
    for a in table(stage, "inputs"):
        key = int(a["item"]), a["role"]
        if key in seen:
            raise ValueError("Duplicate alternative")
        seen.add(key)
        if int(a["new"]):
            if a["role"] != a["issued"]:
                raise ValueError("Wrong method booked")
            slots[a["task"], int(a["serial"]), int(a["slot"])] = (
                int(a["item"]),
                a["role"],
                int(a["tokens"]),
                a["fingerprint"],
            )
    if len(seen) != n * (len(PRIMARY) + len(SECONDARY)):
        raise ValueError("Missing selected view")
    ready = []
    for a in manifest:
        wave = int(a["wave"])
        name = tag(stage, a["family"], wave)
        if name != a["task"]:
            raise ValueError("Unknown group")
        if a["family"] not in members or (waves and wave not in waves):
            continue
        data, digest = load_work(name)
        if digest != a["sha256"] or len(data) != int(a["items"]):
            raise ValueError("Unsealed request")
        calls = tokens = 0
        for i, row in enumerate(data):
            if not row["turns"]:
                raise ValueError("Empty case")
            methods = [q["role"] for q in row["turns"]]
            allowed = PRIMARY if a["family"] == "base" else SECONDARY
            if len(set(methods)) != len(methods) or set(methods) - set(allowed):
                raise ValueError("Repeated or unknown reader")
            if a["family"] == "base" and len(methods) != len(PRIMARY):
                raise ValueError("Missing primary reader")
            for j, t in enumerate(row["turns"]):
                item, role, sz, fingerprint = slots[name, i, j]
                if row["item"] != item or role != t["role"] or len(t["users"]) != 1:
                    raise ValueError("Request order mismatch")
                if t["lengths"] != [[sz, 0]] or not 1 <= sz <= 16384:
                    raise ValueError("Unexpected token price")
                text = formatted(t["users"][0])
                if hashlib.sha256(text.encode()).hexdigest() != fingerprint:
                    raise ValueError("Question, source or template changed")
                tokens += sz
                calls += 1
        if calls != int(a["calls"]) or tokens != int(a["tokens"]):
            raise ValueError("Unaccounted model work")
        if name in ready:
            raise ValueError("Repeated group")
        ready.append(name)
    if not ready:
        raise ValueError("No matching requests")
    return ready


def check(task, complete=True):
    data, digest = load_work(task)
    path = BASE / (task + "-outputs.json")
    if not path.is_file() and not complete:
        return
    results = json.loads(path.read_bytes())
    lines = results["records"]
    if (
        results["digest"] != digest
        or (complete and len(data) != len(lines))
        or len(lines) > len(data)
        or not results["setup"] >= 0
    ):
        raise ValueError("Incompatible generation data")
    for req, obs in zip(data[: len(lines)], lines, strict=True):
        validate(req, obs)
    print(
        "checked",
        task,
        len(lines),
        sum(len(x["results"]) for x in lines),
        round(sum(x["seconds"] for x in lines), 3),
        flush=True,
    )
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["audit", "run", "check"])
    p.add_argument("stage", choices=["pilot", "test"])
    p.add_argument("family", choices=["base", "extra", "all"])
    p.add_argument("waves", type=int, nargs="*")
    a = p.parse_args()
    if any(v < 1 or v > WAVES for v in a.waves) or len(set(a.waves)) != len(a.waves):
        raise ValueError("Wrong or repeated group")
    tasks = queue(a.stage, a.family, a.waves)
    if a.action == "audit":
        for task in tasks:
            audit(task)
        return
    if a.action == "run":
        for task in tasks:
            check(task, complete=False)
        run(tasks)
    for task in tasks:
        check(task)


if __name__ == "__main__":
    main()
