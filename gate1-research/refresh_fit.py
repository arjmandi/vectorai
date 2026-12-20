"""Paired log-prior filter experiment on a development sheet.

All eight writers see identical checked measurements. Only the packet and
public assets enter their reconstruction. Choose the direct selector by
squared state error before opening the prompt process.
"""

import argparse
import hashlib
import json
import resource
from pathlib import Path
from time import perf_counter as clock
from typing import Callable, NamedTuple

import numpy as np
import torch
from front_read import SHEET
from qa_wire import HEADER
from refresh_wire import BLOCK, MAGIC, PROGRAMS, decode, write
from relation_assets import shared
from scope_sources import VERSIONS, prepare
from sign_build import CAP, FULL
from sign_price import strip
from string_screen import source
from surface_fit import CACHE, ROOT
from surface_public import context, embeddings
from text_constraint import alphabet
from turn_wire import finish
from turn_write import sq

from common import digest, save_json, verify

DIRECT = tuple(g for g in PROGRAMS if g != "field")
SPEC = ROOT / "refresh-writes.json"
FOLDER = CACHE / "refresh-dev"


class Format(NamedTuple):
    spec: Path
    dest: Path
    bytes: int
    encode: Callable
    decode: Callable
    check: Callable
    pilot: str
    cap: int = CAP
    programs: tuple[str, ...] = PROGRAMS
    direct: tuple[str, ...] = DIRECT
    fields: tuple[str, ...] = ()


def original_header(w, g, rate):
    f = HEADER.unpack_from(w)
    return (
        len(w) == CAP == f[6]
        and f[0] == MAGIC
        and f[2] == PROGRAMS.index(g)
        and f[7] == CAP - 32
        and f[9] == rate["regions"]
        and f[10] == rate["signs"]
        and finish(f, w[32:]) == w
    )


BASE = Format(SPEC, FOLDER, 32, write, decode, original_header, "refresh-pilot.json")


def folder(row, fmt=BASE):
    return fmt.dest / (str(row["i"]) + "-" + row["version"])


def verify_row(row, archive=False, fmt=BASE):
    if set(row["records"]) != set(fmt.programs):
        raise ValueError("Missing or repeated arm")
    for g, r in row["records"].items():
        rate = r["rate"]
        if not (
            rate["header"] == fmt.bytes
            and rate["prefix"] == rate["padding"] == 0
            and 8 * (fmt.cap - fmt.bytes - rate["regions"]) == rate["interval"]
            and 0 <= rate["extra"] == rate["signs"] <= 8 * (FULL - 32 - rate["regions"])
            and rate["extra"] % 8 == 0
            and np.isfinite(r["loss"])
            and r["loss"] >= 0
        ):
            raise ValueError("Charge mismatch")
        if not archive:
            w = verify(folder(row, fmt) / g, r["sha256"]).read_bytes()
            if not fmt.check(w, g, rate):
                raise ValueError("Wrong packet")
    if row["selected"] != min(fmt.direct, key=lambda g: row["records"][g]["loss"]):
        raise ValueError("Selector changed")
    if fmt.fields and row["selected_field"] != min(
        fmt.fields, key=lambda g: row["records"][g]["loss"]
    ):
        raise ValueError("Field selection changed")


def read_spec(archive=False, fmt=BASE):
    r = json.loads(fmt.spec.read_text())
    rows = r["rows"]
    if (
        r["cap"] != fmt.cap
        or r["block"] != BLOCK
        or r["source"] != digest(SHEET)
        or [(x["i"], x["version"]) for x in rows] != [(i, v) for i in range(5) for v in VERSIONS]
    ):
        raise ValueError("Membership or proposal changed")
    for x in rows:
        verify_row(x, archive, fmt)
    return rows


def fit(angular, h, assets, bank, method, fmt=BASE):
    m, _, p, _, _, _, public = assets
    start = clock()
    data, rate = fmt.encode(angular, p, public, method, fmt.cap)
    t = clock()
    indices, out, meta = fmt.decode(data, p, public, bank)
    if (
        out[32:] != angular[32 : len(out)]
        or len(out) * 8 != 8 * (32 + rate["regions"]) + rate["signs"]
        or any(meta[k] != rate[k] for k in ("extra", "calls", "spare", "interval"))
    ):
        raise ValueError("Nonreproducible block")
    y = context(m, embeddings(m)[indices])
    loss = sq(y - h)
    end = clock()
    return data, dict(
        setting=-1,
        rate=rate,
        loss=loss,
        sha256=hashlib.sha256(data).hexdigest(),
        expanded=hashlib.sha256(out).hexdigest(),
        feasible=meta["feasible"],
        endpoint_calls=meta["endpoint_calls"],
        encode_s=t - start,
        trial_s=end - t,
        fit_s=end - start,
    )


def main(fmt=BASE):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    start = clock()
    assets = shared()
    m, tok = assets[:2]
    m.requires_grad_(False)
    torch.set_num_threads(1)
    bank = alphabet(tok)
    docs, meta = prepare(tok)
    rows = []
    cases = [x for x in json.loads(SHEET.read_text())["rows"] if x["cap"] == FULL]
    for j, item in enumerate(cases, 1):
        i, v = item["i"], item["version"]
        h = context(m, embeddings(m)[docs["dev"][i][v]])
        if (
            item["target"] != hashlib.sha256(h.tobytes()).hexdigest()
            or item["uid"] != meta["dev"][i]["uids"][v]
        ):
            raise ValueError("Wrong target")
        high = strip(source(item), 0)
        dest = folder(item, fmt)
        dest.mkdir(exist_ok=True, parents=True)
        path = dest / "receipt.json"
        if path.is_file():
            row = json.loads(path.read_text())
            if row["input"] != hashlib.sha256(high).hexdigest() or row["target"] != item["target"]:
                raise ValueError("Changed input")
            verify_row(row, fmt=fmt)
        else:
            rec = {}
            for method in fmt.programs:
                data, r = fit(high, h, assets, bank, method, fmt)
                file = dest / method
                if file.exists() and file.read_bytes() != data:
                    raise ValueError("Output changed")
                file.write_bytes(data)
                rec[method] = r
            common = item["arms"]["checked"]
            row = {k: item[k] for k in ("i", "version", "uid", "target", "center", "encoder_s")}
            row.update(
                group=meta["dev"][i]["group"],
                input=hashlib.sha256(high).hexdigest(),
                records=rec,
                energy=sq(h),
                selected=min(fmt.direct, key=lambda g: rec[g]["loss"]),
                pre_s=common["pre_s"] + common["encode_s"],
            )
            if fmt.fields:
                row["selected_field"] = min(fmt.fields, key=lambda g: rec[g]["loss"])
            verify_row(row, fmt=fmt)
            tmp = path.with_suffix(".json.part")
            save_json(tmp, row)
            tmp.replace(path)
        rows.append(row)
        print(j, len(cases), i, v, len(row["records"]), round(clock() - start, 1), flush=True)
        if args.pilot:
            save_json(ROOT / fmt.pilot, row)
            return
    save_json(
        fmt.spec,
        dict(
            cap=fmt.cap,
            block=BLOCK,
            source=digest(SHEET),
            rows=rows,
            elapsed_s=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    read_spec(fmt=fmt)


if __name__ == "__main__":
    main()
