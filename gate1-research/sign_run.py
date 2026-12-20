"""Score chosen width once per method in a fresh process, after verifying the whole panel."""

import gc
import json
import resource
from pathlib import Path
from time import perf_counter as clock
from typing import Callable, NamedTuple

import numpy as np
from polarity_wire import marker
from public_worker import worker
from scope_grade import evaluate
from scope_questions import questions
from scope_sources import prepare
from sign_build import SPEC, folder, read_spec
from sign_packet import GUIDES
from sketch_run import targets
from state_run import MODULES as STATE
from surface_fit import ROOT, checked

from common import digest, save_json, verify

DEST = ROOT / "sign-dev"
MODULES = (*STATE, "sign_interval", "sign_stream", "sign_packet", "sign_reader")


class Panel(NamedTuple):
    spec: Path
    dest: Path
    folder: Callable
    read_spec: Callable
    guides: tuple[str, ...]
    modules: tuple[str, ...]
    entry: str


BASE = Panel(SPEC, DEST, folder, read_spec, GUIDES, MODULES, "sign_reader")


def filename(item, panel=BASE):
    return panel.dest / (panel.folder(item).name + ".json")


def verify_case(item, row, panel=BASE):
    for k in ("i", "version", "group", "target", "uid", "center", "selected"):
        if item[k] != row[k]:
            raise ValueError("Mismatched input")
    if row["source"] != digest(panel.spec) or set(row["outcomes"]) != set(panel.guides):
        raise ValueError("Changed comparison set")
    for g, r in row["outcomes"].items():
        w = item["records"][g]
        if (
            w["sha256"] != r["sha256"]
            or w["expanded"] != r["expanded"]
            or w["loss"] != r["sse"]
            or not np.isfinite(r["sse"])
            or w["feasible"] != r["info"]["feasible"]
            or w["endpoint_calls"] != r["info"]["endpoint_calls"]
            or any(
                r["info"][k] != w["rate"][k]
                for k in ("prefix", "interval", "extra", "calls", "spare")
            )
            or len(r["binding"]) != 2
            or len(r["neural"]) != 2
            or r["n"] != 320
        ):
            raise ValueError("Nonreproducible sign path or score")


def grade(item, doc, tok, h, info, negative, client, panel=BASE):
    if doc.uid != item["uid"]:
        raise ValueError("Wrong prompts")
    prompts = [q["question"] for q in doc.question_rows]
    row = {
        k: item[k]
        for k in ("i", "version", "group", "target", "uid", "center", "energy", "selected")
    }
    out = {}
    for g in panel.guides:
        receipt = item["records"][g]
        data = verify(panel.folder(item) / g, receipt["sha256"]).read_bytes()
        t = clock()
        z = client.ask(data, prompts)
        elapsed = clock() - t
        out[g] = dict(
            sha256=receipt["sha256"],
            wall_s=elapsed,
            info=json.loads(str(z["info"])),
            expanded=str(z["expanded"]),
            **{
                k: np.asarray(z[k]).item()
                for k in (
                    "changed",
                    "accepted",
                    "peak",
                    "read_s",
                    "solve_s",
                    "decode_s",
                    "lift_s",
                    "lex_s",
                    "bind_s",
                    "qa_s",
                )
            },
            **evaluate(doc, tok, h, z, info, negative),
        )
    row.update(
        outcomes=out,
        source=digest(panel.spec),
        grader_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    verify_case(item, row, panel)
    return row


def main(panel=BASE):
    start = clock()
    rows = panel.read_spec()
    tok = checked()
    docs, meta = prepare(tok)
    bank = marker(tok)
    h = targets(rows, docs)
    gc.collect()
    panel.dest.mkdir(exist_ok=True)
    with worker(panel.modules, panel.entry) as c:
        for j, item in enumerate(rows, 1):
            path = filename(item, panel)
            if path.exists():
                verify_case(item, json.loads(path.read_text()), panel)
                continue
            i, v = item["i"], item["version"]
            raw = docs["dev"][i][v]
            info = meta["dev"][i]
            doc = questions(tok, raw, info, v)
            case = grade(item, doc, tok, h[i, v], info, bank, c, panel)
            tmp = path.with_suffix(".json.part")
            save_json(tmp, case)
            tmp.replace(path)
            print(j, len(rows), i, v, len(case["outcomes"]), round(clock() - start, 1), flush=True)


if __name__ == "__main__":
    main()
