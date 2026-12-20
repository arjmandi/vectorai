"""Within-packet development comparisons of endpoint choice and UTF-8 path consistency."""

import argparse
import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
import torch
from cavity_wire import predict
from drop_planes import inputs
from front_read import SHEET, folder
from front_write import RATES
from modifier_wire import dictionary, read
from polarity_wire import marker
from qa_rate import combine
from relation_fit import loaded as weights
from relation_law import model
from relation_order_fit import loaded as order
from scope_sources import prepare
from scope_stage import contrast, evidence
from string_wire import KEYS, SETTINGS, decode_choice, flat, solve, tag
from surface_fit import ROOT
from surface_grade import decoded
from text_constraint import accepted, alphabet
from turn_public import assets

from common import save_csv, save_json, verify


def small():
    tok, p, d = inputs()
    p = combine({**p, **assets()})
    p.update(order())
    public = model(d, weights())
    return tok, p, public, dictionary(tok), alphabet(tok)


def source(row):
    return verify(folder(row) / "checked", row["arms"]["checked"]["sha256"]).read_bytes()


def result(assets, row, methods, raw, info, negative, check):
    tok, p, public, bank, transitions = assets
    orig = source(row)
    i, v, c = row["i"], row["version"], row["cap"]
    if not accepted(raw, transitions):
        raise ValueError("Invalid input direction alphabet")
    initial = None
    records = []
    for key in methods:
        scores = None
        frame = None
        for setting in SETTINGS:
            w = tag(orig, key, setting)
            a, b, base = flat(w)
            if (a, b) != (key, setting) or len(w) != c or w[32:] != orig[32:]:
                raise ValueError("Unexpected packet")
            if scores is None:
                t = clock()
                pkt, _ = read(base, p, bank)
                scores, _ = predict(KEYS[key], pkt, p, public)
                if key == "prior":
                    initial = scores
                if initial is None:
                    raise ValueError("Missing initial distribution")
                frame = base
                common = clock() - t
            if frame != base:
                raise ValueError("Endpoint changed observations")
            t = clock()
            ids, ok = decode_choice(
                scores, initial, p["groups"][pkt["g"]], transitions, key, setting
            )
            dt = clock() - t
            if check:
                confirmed, meta = solve(w, p, bank, public, transitions)
                assert np.array_equal(ids, confirmed) and meta["feasible"] == ok
            stats = evidence(raw, ids, info, negative)
            invalid = not accepted(ids, transitions)
            wrong = np.flatnonzero(ids != raw)
            example = None
            if len(wrong):
                j = int(wrong[0])
                u, z = max(0, j - 3), min(len(ids), j + 4)
                example = dict(
                    j=j, truth=decoded(tok, raw[u:z])[:45], predicted=decoded(tok, ids[u:z])[:45]
                )
            records.append(
                dict(
                    i=i,
                    version=v,
                    group=info["group"],
                    cap=c,
                    kind=setting,
                    method=key,
                    **stats,
                    read_s=common + dt,
                    extra_s=dt,
                    feasible=ok,
                    invalid=invalid,
                    example=example,
                    sha256=hashlib.sha256(w).hexdigest(),
                    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
            )
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    start = clock()
    torch.set_num_threads(1)
    sheet = json.loads(SHEET.read_text())["rows"]
    assets = small()
    tok = assets[0]
    seen, metadata = prepare(tok)
    bank = marker(tok)
    methods = ("prior", "single", "phase", "field") if args.pilot else tuple(KEYS)
    rows = []
    for t, row in enumerate(sheet, 1):
        i, v, c = row["i"], row["version"], row["cap"]
        if args.pilot and (i, v, c) != (2, "original", 512):
            continue
        batch = result(
            assets, row, methods, seen["dev"][i][v], metadata["dev"][i], bank, args.pilot
        )
        rows.extend(batch)
        print(t, i, v, c, round(clock() - start, 1), flush=True)
        if args.pilot:
            for a in batch:
                print(a["method"], a["kind"], a["correct"], a["invalid"], flush=True)
    name = "string-pilot" if args.pilot else "string-dev"
    if not args.pilot:
        table, checks = contrast(rows, 5, modes=methods, kinds=SETTINGS, rates=RATES)
        for t in table:
            sel = [r for r in rows if all(r[x] == t[x] for x in ("cap", "kind", "method"))]
            t.update(invalid=sum(x["invalid"] for x in sel), extra_s=sum(x["extra_s"] for x in sel))
        save_csv(ROOT / f"{name}.csv", table)
        save_csv(ROOT / f"{name}-comparisons.csv", checks)
    save_json(
        ROOT / f"{name}.json",
        dict(rows=rows, time_s=clock() - start, table_bytes=assets[-1].nbytes),
    )


if __name__ == "__main__":
    main()
