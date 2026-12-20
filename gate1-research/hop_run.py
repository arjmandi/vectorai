"""One preregistered rate at a time. Never use partial held quality."""

import argparse
import ast
import json
import platform
from importlib.metadata import version
from time import perf_counter as clock

from hop_choice import ARMS, DIRECT, RATES, RIVALS
from hop_pilot import MODULES
from hop_report import DRAWS, PRIMARY, SEED
from hop_split import SPLIT, take
from hop_trial import models, trial
from public_worker import worker
from relation_isolate import EXTRA, FULL, PUBLIC
from relation_run import PACKAGES
from scope_run import lock as previous
from string_wire import SETTINGS
from surface_fit import ROOT

from common import digest, save_json

PIN = ROOT / "hop-lock.json"
FIXED = (
    "hop-registered.md",
    "hop-split.json",
    "hop-intervals.json",
    "hop-inventory.json",
    "scope-lock.json",
    "hop-choice-check.json",
    "hop-dry.json",
)


def files():
    src = {p.stem: p for p in ROOT.glob("*.py")}
    marked = set()
    todo = [
        "hop_run",
        "hop_report",
        "hop_intervals",
        "hop_choice_check",
        "hop_dry",
        *MODULES,
        *EXTRA,
        *FULL,
        *PUBLIC,
    ]
    while todo:
        key = todo.pop()
        if key in marked:
            continue
        marked.add(key)
        for node in ast.walk(ast.parse(src[key].read_text())):
            if isinstance(node, ast.Import):
                linked = [m.name for m in node.names]
            elif isinstance(node, ast.ImportFrom):
                linked = [node.module]
            else:
                continue
            todo.extend(x for x in linked if x in src)
    return sorted([*FIXED, *[k + ".py" for k in marked]])


def contract():
    return dict(
        files={k: digest(ROOT / k) for k in files()},
        arms=list(ARMS),
        direct=list(DIRECT),
        rivals=list(RIVALS),
        endpoints=list(SETTINGS),
        rates=list(RATES),
        primary=list(PRIMARY),
        seed=SEED,
        draws=DRAWS,
        python=platform.python_version(),
        processor=platform.machine(),
        packages={name: version(name) for name in PACKAGES},
    )


def lock(create=False, archived=False):
    previous(archived=archived)
    real = contract()
    if not PIN.exists():
        if not create:
            raise FileNotFoundError("Run freeze first")
        if (ROOT / "hop-held").exists():
            raise ValueError("Held results before lock")
        save_json(PIN, real)
    saved = json.loads(PIN.read_text())
    if archived:
        for k in ("python", "processor", "packages"):
            real[k] = saved[k]
    if real != saved:
        raise ValueError("Locked experiment changed")
    return digest(PIN)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("freeze", "held", "dev"))
    parser.add_argument("--rate", choices=RATES)
    args = parser.parse_args()
    pin = "development" if args.split == "dev" else lock(args.split == "freeze")
    print(pin, flush=True)
    if args.split == "freeze":
        return
    if not args.rate:
        raise ValueError("One rate required")
    start = clock()
    assets = models()
    spec = json.loads(SPLIT.read_text())
    if args.split == "dev":
        spec["dev"] = spec["dev"][:1]
    total = len(spec[args.split])
    if args.split == "held" and total != 36:
        raise ValueError("Invalid source count")
    with worker(MODULES, "hop_reader") as c:
        for j, (info, doc, raw) in enumerate(take(assets[1], spec, args.split), 1):
            row = trial(info, raw, doc, args.split, args.rate, assets, c, pin)
            if row is not None:
                print(
                    args.split,
                    j,
                    total,
                    args.rate,
                    round(row["total_s"], 1),
                    round(clock() - start, 1),
                    flush=True,
                )
    print("checked", j, total, args.rate, flush=True)


if __name__ == "__main__":
    main()
