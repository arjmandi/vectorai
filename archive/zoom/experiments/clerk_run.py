"""Launch consecutive fresh processes with no cached answers across readers or repetitions."""

import argparse
import json
import subprocess
import sys
from time import perf_counter

from src.clerk import methods, sequence
from src.data import CACHE, ROOT
from src.edge_data import digest
from src.native import extension
from src.outside_model import BASE
from src.pupil_data import weights
from src.pupil_law import MODES
from src.tally_data import verify_base
from src.tally_io import weights as trained
from src.vertex_study import verify

from .clerk_read import GRAFT, config, path
from .common import write
from .enumeration_fit import weights as old
from .pupil_select import frozen, ready
from .tally_select import model_ids


def check():
    for key in (
        "CLERK-PLAN",
        "CLERK-CODE",
        "PUPIL-LAW",
        "PUPIL-FIT-CODE",
        "GRAFT-FIT-CODE",
        "GRAFT-LOCK",
        "ENUMERATION-ENDS",
        "TALLY-FIT",
        "TALLY-SELECTED",
    ):
        verify(key + ".sha256")
    for mode in MODES:
        row = ready(mode)
        frozen(mode)
        if digest(weights(mode, 4)) != row["model_hash"]:
            raise ValueError("Check student archive")
    if (
        digest(trained(4)) != model_ids()[4]
        or digest(old("ends", 4)) != config("enumeration_ends_fit")[-1]["model_hash"]
    ):
        raise ValueError("Base reader changed")
    for row in config("graft_models"):
        if row["sha256"] != digest(GRAFT / (row["name"] + ".cbm")):
            raise ValueError("Different router")
    if digest(CACHE / "reader" / "model.safetensors") != BASE:
        raise ValueError("Different embeddings")
    verify_base()
    for k in ("membership", "census"):
        extension(k)


def run(pilot):
    check()
    suffix = "pilot" if pilot else "time"
    if not pilot:
        verify("CLERK-PILOT.sha256")
    jobs = list(sequence()) if not pilot else [(0, i, t) for i, t in enumerate(methods(), 1)]
    rows = []
    blocks = []
    for rep, i, name in jobs:
        command = [
            sys.executable,
            "-X",
            "faulthandler",
            "-um",
            "experiments.clerk_read",
            str(rep),
            name,
        ]
        t = perf_counter()
        subprocess.run(command, check=True, cwd=ROOT)
        dt = perf_counter() - t
        dst = path(rep, name, pilot)
        stats = json.loads(dst.with_suffix(".json").read_text())
        info = stats["metrics"]
        n = 32 if pilot else 1959
        if (
            info["rep"] != rep
            or info["mode"] != name
            or info["n"] != n
            or info["sha256"] != digest(dst.with_suffix(".npz"))
            or info["total"] > dt
            or info["total"] < info["setup"] + info["seconds"] - 1.0e-6
            or sum(g["n"] for g in stats["queues"]) != n
        ):
            raise ArithmeticError("Inconsistent timing receipt")
        rows.append(dict(position=i, wall=dt, **info))
        blocks.extend(dict(rep=rep, position=i, mode=name, **entry) for entry in stats["queues"])
    write("clerk_" + suffix, rows)
    write("clerk_" + suffix + "_queues", blocks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    run(p.parse_args().pilot)
