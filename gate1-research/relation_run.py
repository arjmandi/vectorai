"""One locked collection panel. Progress by number of complete packets only."""

import argparse
import ast
import json
import platform
from importlib.metadata import version
from time import perf_counter as clock

from relation_assets import shared
from relation_blocks import collection
from relation_design import MENU
from relation_isolate import EXTRA, FULL, PUBLIC, worker
from relation_trial import DIRECT, MODES, bundle, checked, measure, names
from surface_fit import ROOT

from common import digest, save_json

PIN = ROOT / "relation-lock.json"
PRIMARY = ("rrse", "verified", "raw_48", "raw_112", "raw_224", "zoom_mean")
DRAWS = 10000
SEED = 472512
FIXED = (
    "relation-registered.md",
    "relation-blocks.json",
    "relation-split.json",
    "relation-news.json",
    "surface-fit.json",
    "surface-regions.json",
    "turn-public.json",
    "turn-static.json",
    "turn-neural.json",
    "relation-order.json",
    "relation-attention.json",
    "relation-static.json",
)
PACKAGES = ("numpy", "mlx", "torch", "transformers", "tokenizers", "safetensors")


def files():
    src = {p.stem: p for p in ROOT.glob("*.py")}
    marked = set()
    todo = ["relation_run", "relation_report", *FULL, *EXTRA, *PUBLIC]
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
    return sorted([*FIXED, *[src[k].name for k in marked]])


def contract():
    return dict(
        files={k: digest(ROOT / k) for k in files()},
        arms=list(MODES),
        direct=list(DIRECT),
        caps=list(MENU),
        primary=list(PRIMARY),
        draws=DRAWS,
        seed=SEED,
        python=platform.python_version(),
        processor=platform.machine(),
        packages={name: version(name) for name in PACKAGES},
    )


def lock(create=False, archived=False):
    if not PIN.exists():
        if not create:
            raise FileNotFoundError("Run freeze first")
        if (ROOT / "relation-held").exists():
            raise ValueError("Held results already present")
        save_json(PIN, contract())
    previous = json.loads(PIN.read_text())
    actual = contract()
    if archived:
        for k in ("python", "processor", "packages"):
            actual[k] = previous[k]
    if previous != actual:
        raise ValueError("Experiment identity changed")
    return digest(PIN)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scope", choices=["freeze", "held"])
    parser.add_argument("--cap", type=int, choices=MENU)
    args = parser.parse_args()
    pin = lock(args.scope == "freeze")
    print(pin, flush=True)
    if args.scope == "freeze":
        return
    if args.cap is None:
        raise ValueError("One panel at a time")
    cap = args.cap
    models = bundle(shared())
    docs, spec = collection(models[1])
    held = docs["held"]
    cases = spec["held"]["rows"]
    start = clock()
    with worker(complete=True) as client:
        for i, (doc, source) in enumerate(zip(held, cases, strict=True)):
            path, folder = names("held", i, cap)
            if path.exists():
                checked(path, source, "held", i, cap, pin, folder)
                continue
            result = measure("held", i, cap, source, doc, models, client, pin)
            print(
                "held",
                i + 1,
                len(held),
                cap,
                round(result["elapsed_s"], 2),
                round(clock() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    main()
