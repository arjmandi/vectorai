"""Charge the complete service for inference, selection, decisions and all three views."""

import argparse
import json
import subprocess
import sys
from time import perf_counter

from src.clerk import methods, sequence
from src.data import ROOT
from src.edge_data import digest
from src.native import extension
from src.relay_service import path
from src.vertex_study import verify

from .clerk_run import check
from .common import write


def run(pilot):
    check()
    suffix = "pilot" if pilot else "time"
    for label in (
        "CODE",
        "PLAN",
        "CHECK",
        "MEASURE",
        "SELECTIVE",
        "DENSE",
        "SERVICE-PLAN",
        "SERVICE-CODE",
    ):
        verify(f"RELAY-{label}.sha256")
    for label in ("TIME", "GRADE-CODE", "RESULTS", "CHECK"):
        verify(f"CLERK-{label}.sha256")
    if not pilot:
        verify("RELAY-SERVICE-PILOT.sha256")
    extension("relay")
    jobs = list(sequence()) if not pilot else [(0, i, t) for i, t in enumerate(methods(), 1)]
    reports = []
    blocks = []
    for rep, i, name in jobs:
        command = [
            sys.executable,
            "-X",
            "faulthandler",
            "-um",
            "experiments.relay_worker",
            str(rep),
            name,
        ]
        t = perf_counter()
        subprocess.run(command, check=True, cwd=ROOT)
        dt = perf_counter() - t
        dst = path(rep, name, pilot)
        body = json.loads(dst.with_suffix(".json").read_bytes())
        m = body["metrics"]
        n = 32 if pilot else 1959
        if (
            m["rep"] != rep
            or m["mode"] != name
            or m["n"] != n
            or m["sha256"] != digest(dst.with_suffix(".npz"))
            or not dt >= m["total"] >= m["setup"] + m["seconds"] - 1e-6
            or sum(g["n"] for g in body["queues"]) != n
            or len(body["queues"]) != (1 if pilot else 4)
        ):
            raise ArithmeticError("Inconsistent timing receipt")
        reports.append(dict(position=i, wall=dt, **m))
        blocks.extend(dict(rep=rep, position=i, mode=name, **entry) for entry in body["queues"])
    write("relay_live_" + suffix, reports)
    write("relay_live_" + suffix + "_queues", blocks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    run(p.parse_args().pilot)
