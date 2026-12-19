"""Independent graded reads and paired scoring for previously unseen edit locations."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

import innovation
import numpy as np
from common import OUTPUT, save_csv, save_json, verify
from innovation_data import HOME, INDICES, items, path
from innovation_run import ALL, CAP, GLOBAL, LOCAL, cases, location, log
from machine import assets, attributes, observations
from machine.isolate import Client
from phase_isolate import worker
from phase_score import compare, observe, oracle

TABLE = OUTPUT / "exception-outcomes.csv"
CHANGES = OUTPUT / "exception-pairs.csv"
AUDIT = OUTPUT / "exception-audit.csv"

RUN = r"""
import sys
sys.path.insert(0,".")
import innovation,phase_read

def local_only(packet,prior):
    if prior is not None:
        raise ValueError("Unexpected shared model")
    return innovation.solve(packet)[0]

phase_read.recover=local_only
phase_read.main()
"""


@contextmanager
def separate():
    here = Path(__file__).parent
    with tempfile.TemporaryDirectory(prefix="va-local-") as tmp:
        root = Path(tmp)
        (root / "machine").mkdir()
        modules = (
            "innovation",
            "phase_read",
            "phase_static",
            "spectral",
            "record",
            "interpreter",
            "machine/attributes",
            "machine/words",
            "machine/__init__",
            "machine/tree",
            "machine/packet",
        )
        for mod in modules:
            name = mod + ".py"
            shutil.copyfile(here / name, root / name)
        shutil.copyfile(assets.head(), root / "reader.npy")
        shutil.copyfile(assets.word_head(), root / "words.npz")
        env = {
            t: "1"
            for t in (
                "VECLIB_MAXIMUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        }
        with subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", RUN],
            cwd=root,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as p:
            try:
                yield Client(p, "local")
            finally:
                p.stdin.close()
                if p.wait(timeout=30):
                    err = p.stderr.read().decode()
                    if err:
                        raise RuntimeError(err)


def check_numerics(key, wire, r, truth, pred, head, word):
    ref = innovation.solve(wire, reference=True)[0]
    _, alternate = observe(oracle(ref, head, word), truth)
    estimate = r["z"]
    return dict(
        input=key,
        relative=float(np.linalg.norm(ref - estimate) / np.linalg.norm(ref)),
        maximum=float(np.abs(ref - estimate).max()),
        answers_changed=int((alternate.values != pred.values).sum()),
        strict_changed=int((alternate.verified != pred.verified).sum()),
        facts_changed=int((attributes.infer(ref, head)[0] != r["fields"]).any(axis=1).sum()),
    )


def score(doc, case, clients, head, word, cache):
    y = np.load(verify(path(doc.key), case["sha256"]))
    t = observations.prepare(doc, word)
    info = json.loads(log(doc.key).read_text())
    assert tuple(r["method"] for r in info) == ALL
    rows, trans, audit = [], [], []
    for entry in [*info, dict(method="raw", cap=0, used=0)]:
        method = entry["method"]
        if method == "raw":
            result = oracle(y, head, word)
            entry = {key: entry.get(key, "") for key in info[0]}
        else:
            wire = verify(location(doc.key, method), entry["sha256"]).read_bytes()
            assert len(wire) == CAP and not any(wire[entry["used"] :])
            code = "local" if method in LOCAL else ("spectral" if method in GLOBAL else method)
            result = clients[code].request(wire)
            if result["z"].shape != y.shape:
                raise ArithmeticError("Incomplete trajectory")
        stats, pred = observe(result, t)
        if (
            method == "local_ode"
            and doc.index == INDICES[0]
            and doc.order in ("structured", "edit42")
        ):
            audit.append(check_numerics(doc.key, wire, result, t, pred, head, word))
        entry["input"] = doc.key
        rows.append(
            dict(
                index=doc.index,
                order=doc.order,
                positions=len(y),
                questions=len(t.questions),
                error_sq=float(np.sum((y - result["z"]) ** 2)),
                energy=float(np.sum(y * y)),
                solve_s=float(result["solve_s"]),
                read_s=float(result["read_s"]),
                **entry,
                **stats,
            )
        )
        if doc.order == "structured":
            cache[method] = pred
        elif doc.order.startswith("edit") or doc.order == "reworded":
            mask = np.repeat(doc.edits, 6)
            first = cache[method]
            groups = (
                (("edited", mask), ("unaffected", ~mask))
                if doc.order.startswith("edit")
                else (("paraphrase", ~mask),)
            )
            for label, idx in groups:
                trans.append(
                    dict(
                        index=doc.index,
                        order=doc.order,
                        subset=label,
                        method=method,
                        **compare(first, pred, idx),
                        original=int(first.verified[idx].sum()),
                        revised=int(pred.verified[idx].sum()),
                        gained=int((~first.verified[idx] & pred.verified[idx]).sum()),
                        lost=int((first.verified[idx] & ~pred.verified[idx]).sum()),
                    )
                )
    return rows, trans, audit


def file(i):
    return HOME / "scores" / f"{i:02d}.json"


def run(indices):
    with np.load(assets.word_head()) as bag:
        w = dict(bag)
    head = np.load(assets.head())
    manifest = {r["input"]: r for r in cases()}
    with ExitStack() as stack:
        clients = {
            k: stack.enter_context(worker(k)) for k in ("spectral", "period", "tree_0", "tree_1")
        }
        clients["local"] = stack.enter_context(separate())
        for i in indices:
            if file(i).exists():
                continue
            tables = [[], [], []]
            cache = {}
            for doc in items(i):
                pieces = score(doc, manifest[doc.key], clients, head, w, cache)
                for table, piece in zip(tables, pieces, strict=True):
                    table.extend(piece)
            save_json(file(i), tables)
            print("graded", i, flush=True)


def combine():
    tables = [[], [], []]
    for i in INDICES:
        for output, rows in zip(tables, json.loads(file(i).read_text()), strict=True):
            output.extend(rows)
    for name, rows in zip((TABLE, CHANGES, AUDIT), tables, strict=True):
        save_csv(name, rows)
    print("graded", *(len(t) for t in tables))


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--numbers", nargs="*", type=int, choices=INDICES, default=INDICES)
    q.add_argument("--report", action="store_true")
    args = q.parse_args()
    run(args.numbers)
    if args.report:
        combine()
