"""One 448-byte sign code per method and development version, selected before reading."""

import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
import torch
from front_read import SHEET
from qa_wire import HEADER
from relation_assets import shared
from scope_sources import VERSIONS, prepare
from sign_packet import GUIDES, MAGIC, MODES, WIDTHS, decode, write
from sign_price import strip
from string_screen import source
from surface_fit import CACHE, ROOT
from surface_public import context, embeddings
from text_constraint import alphabet
from turn_wire import finish
from turn_write import sq

from common import digest, save_json, verify

CAP = 448
FULL = 512
SPEC = ROOT / "sign-writes.json"
FOLDER = CACHE / "sign-dev"
DIRECT = tuple(g for g in GUIDES if g != "field")


def folder(item):
    return FOLDER / (str(item["i"]) + "-" + item["version"])


def check(data, record, guide):
    f = list(HEADER.unpack_from(data))
    d = record["rate"]
    if not (
        len(data) == CAP == f[6]
        and f[0] == MAGIC
        and MODES[f[2]] == (guide, record["setting"])
        and finish(f, data[32:]) == data
        and f[7] == CAP - 32
        and d["regions"] == f[9]
        and d["header"] == 32
        and d["padding"] == 0
        and d["signs"] == f[10] == d["prefix"] + d["extra"]
        and d["prefix"] + d["interval"] == 8 * (CAP - 32 - f[9])
        and 0 <= f[10] <= 8 * (FULL - 32 - f[9])
        and f[10] % 8 == 0
        and np.isfinite(record["loss"])
        and record["loss"] >= 0
        and hashlib.sha256(data).hexdigest() == record["sha256"]
    ):
        raise ValueError("Invalid measurement debit")


def fit(angular, h, assets, transitions, guide):
    """No labels or prompts. Score each width using the target matrix only."""
    m, _, p, _, _, _, public = assets
    reports = []
    packets = []
    full_body = angular[32:]
    for setting in WIDTHS:
        t = clock()
        data, debit = write(angular, p, public, guide, setting, CAP)
        w = clock()
        labels, expanded, details = decode(data, p, public, transitions)
        if (
            expanded[32:] != full_body[: len(expanded) - 32]
            or len(expanded) * 8 != 8 * (32 + debit["regions"]) + debit["signs"]
        ):
            raise ValueError("Coding has changed a sign")
        restored = context(m, embeddings(m)[labels])
        loss = sq(restored - h)
        end = clock()
        r = dict(
            setting=setting,
            loss=loss,
            sha256=hashlib.sha256(data).hexdigest(),
            expanded=hashlib.sha256(expanded).hexdigest(),
            rate=debit,
            encode_s=w - t,
            trial_s=end - w,
            feasible=details["feasible"],
            endpoint_calls=details["endpoint_calls"],
        )
        check(data, r, guide)
        reports.append(r)
        packets.append(data)
    opt = min(range(len(reports)), key=lambda j: reports[j]["loss"])
    return packets[opt], dict(
        **reports[opt], options=reports, fit_s=sum(z["encode_s"] + z["trial_s"] for z in reports)
    )


def verify_row(row, archive=False):
    if set(row["records"]) != set(GUIDES):
        raise ValueError("Inconsistent method list")
    for guide in GUIDES:
        r = row["records"][guide]
        if [x["setting"] for x in r["options"]] != list(WIDTHS):
            raise ValueError("Missing comparison")
        best = min(r["options"], key=lambda x: x["loss"])
        if any(r[k] != v for k, v in best.items()):
            raise ValueError("Changed selection")
        if not archive:
            data = verify(folder(row) / guide, r["sha256"]).read_bytes()
            check(data, r, guide)
    winner = min(DIRECT, key=lambda g: row["records"][g]["loss"])
    if row["selected"] != winner:
        raise ValueError("Invalid direct selection")


def read_spec(archive=False):
    raw = json.loads(SPEC.read_text())
    rows = raw["rows"]
    if (
        raw["source"] != digest(SHEET)
        or raw["cap"] != CAP
        or [(x["i"], x["version"]) for x in rows] != [(i, v) for i in range(5) for v in VERSIONS]
    ):
        raise ValueError("Source list changed")
    for r in rows:
        verify_row(r, archive)
    return rows


def main():
    start = clock()
    assets = shared()
    m, tok = assets[:2]
    m.requires_grad_(False)
    torch.set_num_threads(1)
    transitions = alphabet(tok)
    docs, meta = prepare(tok)
    cases = [x for x in json.loads(SHEET.read_text())["rows"] if x["cap"] == FULL]
    rows = []
    for item in cases:
        i, v = item["i"], item["version"]
        if item["uid"] != meta["dev"][i]["uids"][v]:
            raise ValueError("Changed membership")
        h = context(m, embeddings(m)[docs["dev"][i][v]])
        if hashlib.sha256(h.tobytes()).hexdigest() != item["target"]:
            raise ValueError("Target changed")
        orig = source(item)
        angular = strip(orig, 0)
        dest = folder(item)
        dest.mkdir(exist_ok=True, parents=True)
        path = dest / "receipt.json"
        if path.is_file():
            row = json.loads(path.read_text())
            verify_row(row)
            if (
                row["target"] != item["target"]
                or row["input"] != hashlib.sha256(angular).hexdigest()
            ):
                raise ValueError("Changed original measurement")
        else:
            rec = {}
            for guide in GUIDES:
                data, r = fit(angular, h, assets, transitions, guide)
                p = dest / guide
                if p.exists() and p.read_bytes() != data:
                    raise ValueError("Previous write changed")
                p.write_bytes(data)
                rec[guide] = r
            common = item["arms"]["checked"]
            row = {k: item[k] for k in ("i", "version", "uid", "target", "center", "encoder_s")}
            row.update(
                group=meta["dev"][i]["group"],
                input=hashlib.sha256(angular).hexdigest(),
                records=rec,
                energy=sq(h),
                selected=min(DIRECT, key=lambda g: rec[g]["loss"]),
                pre_s=common["pre_s"] + common["encode_s"],
            )
            verify_row(row)
            save_json(path, row)
        rows.append(row)
        print(
            len(rows), len(cases), i, v, len(row["records"]), round(clock() - start, 1), flush=True
        )
    save_json(
        SPEC,
        dict(
            cap=CAP,
            source=digest(SHEET),
            rows=rows,
            elapsed_s=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    read_spec()


if __name__ == "__main__":
    main()
