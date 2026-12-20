"""Swap the fully decoded observations between laws to isolate transport from inference.

Outside the competition. A shorter dyadic record under one predictor need
not fit with another one. The underlying observations are held fixed here.
"""

import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
import torch
from angular_wire import inspect, read
from front_read import SHEET
from refresh_fit import folder, read_spec
from refresh_run import PANEL
from refresh_wire import BLOCK, restore
from relation_assets import shared
from scope_sources import prepare
from sign_forecast import evidence
from sign_packet import raw
from sign_price import strip
from sign_refresh import Filter
from sign_run import filename, verify_case
from state_head import revise
from string_screen import source
from surface_fit import ROOT
from surface_grade import decoded
from surface_public import context, embeddings
from text_constraint import alphabet, best_path
from turn_write import sq

from common import save_json, verify

RULES = ("field", "single")


@torch.inference_mode()
def endpoint(data, p, public, bank, method):
    f, b = inspect(data)
    initial = read(raw(f, b[: f[9]]), p)
    m = Filter(initial, p, public)
    z = m.start
    loglike = np.zeros_like(initial["log_likelihood"], dtype=float)
    for part in evidence(data, p, BLOCK):
        z, _ = m.forecast(method, z, loglike)
        loglike += part
    _, prob = m.forecast(method, z, loglike)
    groups = p["groups"][initial["g"]]
    choice, ok = best_path(prob, groups, bank)
    if not ok:
        raise ValueError("Invalid byte sequence")
    return groups[np.arange(len(groups)), choice]


def detail(tok, gold, recovered, j):
    # A single public piece may be a fragment of a Unicode character.
    a, b = max(0, j - 2), min(len(gold), j + 4)
    return dict(
        position=int(j),
        required=decoded(tok, gold[a:b])[:80],
        read=decoded(tok, recovered[a:b])[:80],
        range=[int(a), int(b)],
    )


def measure(assets, bank, data, method, truth, h):
    m, tok, p, d, _, _, public = assets
    u = endpoint(data, p, public, bank, method)
    y = context(m, embeddings(m)[u])
    final, check = revise(y, m, p, d)
    missing = np.flatnonzero(truth != final)
    return (
        dict(
            rule=method,
            signs=inspect(data)[0][10],
            sse=sq(y - h),
            first=int((u == truth).sum()),
            right=int(len(truth) - len(missing)),
            failed=[detail(tok, truth, final, int(j)) for j in missing[:2]],
            projection=check["resulting_sse"],
            matched=bool(check["accepted"]),
            lexical=hashlib.sha256(final.astype("<i4").tobytes()).hexdigest(),
        ),
        u,
        final,
    )


def main():
    start = clock()
    torch.set_num_threads(1)
    assets = shared()
    m, tok, p, d, _, _, public = assets
    m.requires_grad_(False)
    bank = alphabet(tok)
    docs, _ = prepare(tok)
    high = {
        x["version"]: strip(source(x), 0)
        for x in json.loads(SHEET.read_text())["rows"]
        if x["i"] == 2 and x["cap"] == 512
    }
    cases = [x for x in read_spec() if x["i"] == 2]
    results = []
    for item in cases:
        v = item["version"]
        case = json.loads(filename(item, PANEL).read_text())
        verify_case(item, case, PANEL)
        truth = np.asarray(docs["dev"][2][v])
        h = context(m, embeddings(m)[truth])
        if hashlib.sha256(h.tobytes()).hexdigest() != item["target"]:
            raise ValueError("Changed reference")
        paths = {}
        by_rule = {}
        for g in RULES:
            r = item["records"][g]
            packet = verify(folder(item) / g, r["sha256"]).read_bytes()
            data, _, method, _ = restore(packet, p, public)
            if method != g or data[32:] != high[v][32 : len(data)]:
                raise ValueError("Wrong prefix")
            paths[method] = data
        paths["full"] = high[v]
        for origin, data in paths.items():
            for method in RULES:
                if (data, method) not in by_rule:
                    by_rule[data, method] = measure(assets, bank, data, method, truth, h)
                rec, u, final = by_rule[data, method]
                if origin == method:
                    actual = case["outcomes"][method]
                    if (
                        rec["sse"] != actual["sse"]
                        or rec["lexical"] != actual["lexical_digest"]
                        or rec["first"] != actual["first_correct"]
                        or rec["right"] != actual["correct"]
                    ):
                        raise ValueError("Crossed experiment cannot replay its diagonal")
                row = dict(i=2, version=v, transport=origin, **rec)
                if method == "single":
                    _, a, b = by_rule[data, "field"]
                    row.update(
                        different_first=int((u != a).sum()), different_final=int((final != b).sum())
                    )
                results.append(row)
        print(v, len(results), round(clock() - start, 1), flush=True)
    save_json(
        ROOT / "refresh-cross.json",
        dict(
            rows=results,
            elapsed_s=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
