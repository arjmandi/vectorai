"""Launch a complete, frozen counterfactual panel. Resume only on verified receipts."""

import argparse
import ast
import json
import platform
from importlib.metadata import version
from time import perf_counter as clock

from counter_data import MANIFEST, split
from counter_head import bundle
from counter_reader import DIRECT
from counter_screen import RATES
from counter_trial import MODULES, checked, names, trial
from counter_write import ARMS, MENU
from public_worker import worker
from relation_assets import shared
from relation_isolate import EXTRA, FULL, PUBLIC
from relation_run import PACKAGES
from relation_run import lock as verify_previous
from surface_fit import ROOT

from common import digest, save_json

PIN = ROOT / "counter-lock.json"
FIXED = (
    "counter-registered.md",
    MANIFEST.name,
    "counter-overlap.json",
    "counter-prompt-ceiling.json",
    "relation-lock.json",
)
PRIMARY = ("rrse", "both", "edited_both", "raw_48", "raw_112", "raw_224", "zoom_mean")
DRAWS = 10000
SEED = 701228


def sources():
    local = {p.stem: p for p in ROOT.glob("*.py")}
    marked = set()
    todo = ["counter_run", "counter_report", *MODULES, *EXTRA, *FULL, *PUBLIC]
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
        arms=list(ARMS),
        selector=list(DIRECT),
        caps=list(RATES),
        menu=[list(t) for t in MENU],
        primary=list(PRIMARY),
        draws=DRAWS,
        seed=SEED,
        python=platform.python_version(),
        processor=platform.machine(),
        packages={name: version(name) for name in PACKAGES},
    )


def lock(create=False, archived=False):
    verify_previous(archived=archived)
    if not PIN.exists():
        if not create:
            raise FileNotFoundError("Run freeze first")
        if (ROOT / "counter-held").exists():
            raise ValueError("Held results present before freeze")
        save_json(PIN, contract())
    actual = contract()
    previous = json.loads(PIN.read_text())
    if archived:
        for k in ("python", "processor", "packages"):
            actual[k] = previous[k]
    if previous != actual:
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
        raise ValueError("Set the rate for one complete panel")
    cap = args.cap
    models = bundle(shared())
    docs, spec = split(models[1])
    held = docs["held"]
    cases = spec["held"]["rows"]
    start = clock()
    with worker(MODULES, "counter_reader") as client:
        for i, (pair, source) in enumerate(zip(held, cases, strict=True)):
            path, folder = names("held", i, cap)
            if path.exists():
                checked(path, source, "held", i, cap, pin, folder)
                continue
            row = trial("held", i, cap, source, pair, models, client, pin)
            print(
                "held",
                i + 1,
                len(held),
                cap,
                round(row["elapsed_s"], 2),
                round(clock() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    main()
