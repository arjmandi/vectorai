"""Sparse response logs for single-sentence interventions. Reuse the initial pass per article."""

import csv
import sys
from time import perf_counter

import numpy as np
import torch

from src.data import ROOT
from src.edge_data import DIR, digest, inputs
from src.edge_reader import Packing, Reader, pack
from src.occlusion import DEPTHS, THRESHOLD, cases, independent, read, sparse, write

from .common import write as save_rows
from .edge_fit import margins


def where(split):
    return DIR / ("omit_" + split)


def fields(step):
    return f"p{step}", f"k{step}", f"z{step}"


def part(directory, index):
    return directory / f"part{index:03d}.npz"


def budget(reader, records, ptr, raw, start, stop, subset, verify, job):
    rows = []
    arrays = {k: [None, [], []] for k in DEPTHS}
    init = {k: [0] for k in DEPTHS}
    for i in range(start, stop):
        t0 = perf_counter()
        block = pack(records[i], Packing())
        saved, att, current = write(reader, block)
        original = raw[ptr[i] : ptr[i + 1]]
        different = int(np.sum(current.numpy() != original))
        if different:
            raise ArithmeticError(("Initial reader does not replay", different))
        queue = cases(block)
        cost = perf_counter() - t0
        for seq, event in enumerate(queue[:subset]):
            total = len(event.rows)
            width = len(event.tokens)
            prior = original[event.rows]
            details = dict(
                split=job,
                article=i,
                sentence=event.sentence,
                tokens=len(block.tokens),
                remain=width,
                initial_entities=len(block.locations),
                alive=len(event.entities),
                pairs=total,
                start=cost if seq == 0 else 0.0,
                initial=int((prior > THRESHOLD).sum()),
            )
            for depth in DEPTHS:
                a = perf_counter()
                z = (
                    read(reader, event, saved, att, depth).numpy()
                    if total
                    else np.empty((0, 96), "f")
                )
                spent = perf_counter() - a
                ids, values = sparse(original, z, event.rows, ptr[i], depth)
                if int((values > THRESHOLD).sum()) != int((z > THRESHOLD).sum()):
                    raise ArithmeticError("Positive omitted by sparse table")
                arrays[depth][1].append(ids)
                arrays[depth][2].append(values)
                init[depth].append(init[depth][-1] + len(ids))
                details[f"seconds_{depth}"] = spent
                details[f"count_{depth}"] = len(ids)
            if verify and total:
                target = independent(reader, block, event).numpy()
                gap = float(np.max(np.abs(z - target)))
                details["mask_error"] = gap
                details["mask_changes"] = int(np.sum((z > THRESHOLD) != (target > THRESHOLD)))
                if gap > 1e-3:
                    raise ArithmeticError(("Alternate attention implementation", gap))
            else:
                details["mask_error"] = ""
                details["mask_changes"] = ""
            rows.append(details)
        del saved, att, current
    packed = {}
    for d, groups in arrays.items():
        p, i, x = fields(d)
        packed[p] = np.asarray(init[d], "i")
        packed[i] = np.concatenate(groups[1])
        packed[x] = np.concatenate(groups[2])
    return rows, packed


def checkpoint(key):
    path = ROOT / (key + ".sha256")
    if not path.is_file():
        raise FileNotFoundError(path)
    for line in path.read_text().splitlines():
        val, name = line.split(None, 1)
        if digest(ROOT / name) != val:
            raise ValueError(f"{name} changed")


def run(job, resume=False):
    if job not in ("pilot", "dev", "test"):
        raise ValueError("Check split")
    if job == "test":
        for key in ("OCCLUSION-PLAN", "OCCLUSION-READY"):
            checkpoint(key)
    split = "dev" if job == "pilot" else job
    directory = where(job)
    directory.mkdir(exist_ok=True)
    records = inputs(split)
    ptr, raw = margins(split)
    torch.set_num_threads(1)
    reader = Reader()
    full = []
    start = perf_counter()
    until = 6 if job == "pilot" else len(records)
    for i in range(0, until, 10):
        path = part(directory, i)
        log = path.with_suffix(".csv")
        seal = path.with_suffix(".hash")
        if resume and seal.is_file() and seal.read_text().strip() == digest(path) + digest(log):
            with log.open() as f:
                rows = list(csv.DictReader(f))
            print("reuse", job, i, len(rows), flush=True)
        else:
            rows, packed = budget(
                reader,
                records,
                ptr,
                raw,
                i,
                min(i + 10, until),
                2 if job == "pilot" else None,
                job == "pilot",
                job,
            )
            temp = path.with_suffix(".stage.npz")
            np.savez_compressed(temp, **packed)
            temp.replace(path)
            with log.open("w", newline="") as f:
                sink = csv.DictWriter(f, fieldnames=rows[0].keys())
                sink.writeheader()
                sink.writerows(rows)
            seal.write_text(digest(path) + digest(log) + "\n")
        full.extend(rows)
        print(job, min(i + 10, until), len(full), round(perf_counter() - start, 3), flush=True)
    save_rows("occlusion_" + job + "_writes", full)


if __name__ == "__main__":
    run(sys.argv[1], "resume" in sys.argv[2:])
