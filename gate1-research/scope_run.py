"""One locked rate at a time. Never grade an incomplete held set."""

import argparse
import ast
import json
import platform
from importlib.metadata import version
from time import perf_counter as clock

from counter_run import lock as previous
from public_worker import worker
from relation_isolate import EXTRA, FULL, PUBLIC
from relation_run import PACKAGES
from scope_fit import ALL, DIRECT, ELIGIBLE, MENU, METHOD, RATES, REFERENCE, SEARCH
from scope_report import DRAWS, PRIMARY, SEED
from scope_sources import SPEC, prepare
from scope_trial import MODULES, assets, checked, names, trial
from surface_fit import ROOT

from common import digest, save_json

PIN = ROOT / "scope-lock.json"
FIXED = (
    "scope-registered.md",
    SPEC.name,
    "scope-audit.json",
    "scope-questions.json",
    "scope-precision.json",
    "scope-dry.json",
    "scope-prune.json",
    "counter-lock.json",
)


def sources():
    local = {p.stem: p for p in ROOT.glob("*.py")}
    marked = set()
    todo = ["scope_run", "scope_report", *MODULES, *EXTRA, *FULL, *PUBLIC]
    while todo:
        key = todo.pop()
        if key in marked:
            continue
        marked.add(key)
        for node in ast.walk(ast.parse(local[key].read_text())):
            if isinstance(node, ast.Import):
                linked = [m.name for m in node.names]
            elif isinstance(node, ast.ImportFrom):
                linked = [node.module]
            else:
                continue
            todo.extend(x for x in linked if x in local)
    return sorted([*FIXED, *[local[k].name for k in marked]])


def contract():
    return dict(
        files={k: digest(ROOT / k) for k in sources()},
        arms=list(ALL),
        direct=list(DIRECT),
        eligible=list(ELIGIBLE),
        method=METHOD,
        reference=list(REFERENCE),
        search={k: [list(t) for t in options] for k, options in SEARCH.items()},
        menu=list(MENU),
        caps=list(RATES),
        primary=list(PRIMARY),
        draws=DRAWS,
        seed=SEED,
        python=platform.python_version(),
        processor=platform.machine(),
        packages={name: version(name) for name in PACKAGES},
    )


def lock(create=False, archived=False):
    previous(archived=archived)
    if not PIN.exists():
        if not create:
            raise FileNotFoundError("Run freeze first")
        if (ROOT / "scope-held").exists():
            raise ValueError("Unexpected results before freeze")
        save_json(PIN, contract())
    actual = contract()
    sealed = json.loads(PIN.read_text())
    if archived:
        for k in ("python", "processor", "packages"):
            actual[k] = sealed[k]
    if actual != sealed:
        raise ValueError("Frozen experiment changed")
    return digest(PIN)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scope", choices=["freeze", "held"])
    parser.add_argument("--cap", type=int, choices=RATES)
    args = parser.parse_args()
    pin = lock(args.scope == "freeze")
    print(pin, flush=True)
    if args.scope == "freeze":
        return
    if args.cap is None:
        raise ValueError("One cap required")
    cap = args.cap
    models = assets()
    docs, spec = prepare(models[0][1])
    held = docs["held"]
    cases = spec["held"]
    t = clock()
    with worker(MODULES, "scope_reader") as c:
        for i, (versions, source) in enumerate(zip(held, cases, strict=True)):
            path, folder = names("held", i, cap)
            if path.exists():
                checked(path, source, "held", i, cap, pin, folder)
                continue
            row = trial("held", i, cap, source, versions, models, c, pin)
            print(
                "held",
                i + 1,
                len(held),
                cap,
                round(row["elapsed_s"], 2),
                round(clock() - t, 1),
                flush=True,
            )


if __name__ == "__main__":
    main()
