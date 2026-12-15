"""Run one whole edition at a time. No evaluation answers or model quality are read here."""

import argparse
import json
import shutil
import subprocess
import sys
import time

import numpy as np

from src.data import ROOT
from src.edge_data import digest
from src.tangent_data import PREVIOUS

from .common import write
from .shelves_fit import location
from .shelves_plan import FOLDER, OPTIONS, SOURCE, TITLES, codes, selection


def load(b, kind):
    return json.loads((FOLDER / f"{kind}-{b}.json").read_bytes())


def inspect(b, specs):
    doc, ask, seal, read = [load(b, k) for k in ("docs", "questions", "sealed", "read")]
    order_path = FOLDER / f"orders-{b}.npz"
    record_path = FOLDER / f"sealed-{b}.json"
    ids, ptr = codes(b)
    expected = {(k, s.key) for k, s in specs.items()}
    if (
        any(r["book"] != b for r in (doc, ask, seal, read))
        or doc != seal["source"]
        or doc["sha256"] != read["v"]
        or doc["source"] != ask["source"]
        or doc["source"] != digest(SOURCE / f"source-{b}.json")
        or doc["n"] != len(ptr) - 1
        or doc["positions"] != len(ids)
        or ask["sha256"] != digest(FOLDER / f"ask-{b}.npz")
        or read["record"] != digest(record_path)
        or read["choices"] != digest(order_path)
        or read["direct"] != digest(SOURCE / f"scores-{b}.npz")
        or read["trained"] != digest(SOURCE / f"pred-local-{b}.npz")
        or {(r["reader"], r["candidate"]) for r in seal["records"]} != expected
    ):
        raise ValueError(f"Incomplete or changed study at title {b}")
    for r in seal["records"]:
        p = location(b, OPTIONS[r["candidate"]])
        if (
            r["sha256"] != digest(p)
            or r["record"] != p.stat().st_size
            or r["record"] > 3 * len(ids)
        ):
            raise ValueError("Check packet")
    with np.load(order_path, allow_pickle=False) as f:
        if len(f.files) != 31:
            raise ValueError("Missing comparisons")
        for key in f.files:
            n = 9 if key.startswith("metric_") else 32
            if f[key].shape != (ask["n"], n):
                raise ValueError("Check score shapes")
    return doc, ask, seal, read


def runner(b, options, keep):
    print("begin", b, time.asctime(time.gmtime()), flush=True)
    file = FOLDER / f"v-{b}.npy"
    if (FOLDER / f"read-{b}.json").exists():
        inspect(b, options)
        print("verified", b, flush=True)
        return
    if shutil.disk_usage(FOLDER).free < 3 * 2**30:
        raise OSError("Insufficient space for temporary projection")
    old = [
        PREVIOUS / ".venv" / "bin" / "python",
        "-B",
        ROOT / "experiments" / "shelves_encode.py",
        PREVIOUS,
        FOLDER,
        ROOT / "results",
    ]

    def execute(args):
        subprocess.run([*args, str(b)], cwd=ROOT, check=True)

    made = not file.exists()
    if made:
        if (FOLDER / f"sealed-{b}.json").exists():
            raise ValueError("Input for sealed book missing. Check state.")
        execute([*old, "docs"])
    if not (FOLDER / f"sealed-{b}.json").exists():
        execute([sys.executable, "-um", "experiments.shelves_fit"])
    if not (FOLDER / f"questions-{b}.json").exists():
        execute([*old, "questions"])
    execute([sys.executable, "-um", "experiments.shelves_read"])
    meta, _, _, _ = inspect(b, options)
    if made and not keep:
        # Only the fresh, private binary16 source matrix created in this process is temporary.
        if (
            file.is_symlink()
            or file.resolve().parent != FOLDER.resolve()
            or file.stat().st_nlink != 1
            or digest(file) != meta["sha256"]
        ):
            raise ValueError("Unexpected scratch file")
        file.unlink()
    print("verified", b, time.asctime(time.gmtime()), flush=True)


def summarize(specs):
    tables = {k: [] for k in ("source", "records", "write", "times", "checks", "ranks")}
    for b in TITLES:
        doc, ask, seal, read = inspect(b, specs[b])
        tables["source"].extend([doc, ask])
        tables["records"].extend(dict(book=b, **row) for row in seal["records"])
        t = seal["profiles"]
        tables["write"].append(
            dict(
                book=b,
                prepare=t["prepare"],
                reference=t["reference"] - t["prepare"],
                fit=t["compile"] - t["reference"],
                verify=t["verified"] - t["compile"],
                total=t["verified"],
                probes=seal["positions"],
                dictionary=seal["shared"],
                selected=read["record"],
            )
        )
        tables["times"].extend(read["events"])
        tables["checks"].extend(read["parity"])
        tables["ranks"].append(
            {k: read[k] for k in ("book", "v", "choices", "record", "direct", "trained")}
        )
    for k, data in tables.items():
        write("shelves_" + k, data)
    print("sealed", len(TITLES), len(tables["records"]), len(tables["checks"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--keep-projections", action="store_true", help="retain the optional original V arrays"
    )
    parser.add_argument("--verify-only", action="store_true", help="recheck all existing rankings")
    args = parser.parse_args()
    _, specs = selection()
    if not args.verify_only:
        for b in TITLES:
            runner(b, specs[b], args.keep_projections)
    summarize(specs)


if __name__ == "__main__":
    main()
