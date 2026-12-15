"""Verify the frozen choice and complete schedules before reading any panel references."""

import csv
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import orjson

from src.data import RESULTS
from src.overview import tokens
from src.subview_check import compare
from src.subview_offer import proposals

from .common import write
from .edit_build import features, get
from .ladder_data import ROOT
from .ladder_views import LEVELS
from .subview_build import AREA, encode
from .subview_policy import schedules
from .subview_read import FITS, output, pool

SIMILARITY = (
    "subview",
    "direct",
    "projection",
    "control",
    "whole.balanced",
    "paths.balanced",
    "paths.pooled",
    "paths.directional",
)


def verify(group):
    if group not in ("remaining", "older"):
        raise ValueError("Check evaluation panel")
    for item in ("FIT", "NET", "CHECK", "SELECT", "FROZEN", group):
        for line in Path(f"SUBVIEW_{item}.sha256").read_text().splitlines():
            checksum, name = line.split(None, 1)
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != checksum:
                raise ArithmeticError("Changed file " + name)
    rows = schedules(group)
    if (
        list(rows) != pool(group)
        or sum(map(len, rows.values())) != {"remaining": 919, "older": 1220}[group]
    ):
        raise ArithmeticError("Check panels")
    return rows


def diagnostic(doc, offer, credit, j, f):
    for fit in FITS:
        values = compare(
            offer.count,
            offer.size,
            credit,
            f[f"{fit}.h_{j}"],
            f[f"{fit}.d_{j}"],
            f[f"{fit}.balanced_{j}"],
        )
        for y in values:
            yield dict(part=doc.part, index=doc.i, id=doc.identifier, level=LEVELS[j], fit=fit, **y)


def text_file(part):
    return AREA / f"wording-{part}.json"


def older_values(p):
    prior = {}
    with open(RESULTS / f"ladder_audit_{p.removeprefix('ladder_')}.csv") as f:
        for x in csv.DictReader(f):
            prior[x["id"], x["method"]] = float(x["macro"])
    return prior


def run(group):
    sealed = verify(group)
    observed = []
    errors = []
    begin = time.perf_counter()
    for part, plans in sealed.items():
        labels = orjson.loads((ROOT / f"held-{part}.json").read_bytes())
        prior = older_values(part) if group == "older" else None
        text = []
        for (doc, obs), ref, (_, i, identity, chosen) in zip(
            features(part), labels, plans, strict=True
        ):
            if doc.i != i or not doc.identifier == ref["id"] == identity:
                raise ValueError("Missing or repeated article")
            row = get(part, i, True)
            offers = [proposals(doc, obs, row, j) for j in range(3)]
            doc.target = [tokens(s) for s in ref["targets"]]
            credit = encode(doc, row, offers, doc.target)
            y = [item["grade"] for item in credit]
            chosen["oracle"] = row.paths.best(y)
            chosen["oracle_free"] = row.paths.best(y, True)
            with np.load(output(part, i)) as f:
                if f["identifier"].item() != identity:
                    raise ValueError("Incorrect field file")
                for j in range(3):
                    errors.extend(diagnostic(doc, offers[j], credit[j], j, f))
            texts = {}
            seen = {}
            for name, plan in chosen.items():
                key = tuple(plan)
                if key not in seen:
                    view = row.unpack(key)
                    metrics = doc.metrics(view, ref["body"])
                    score = np.mean([v[k] for v, k in zip(y, key, strict=True)])
                    if abs(score - metrics["macro"]) > 1.0e-10:
                        raise ArithmeticError("Different tokenization")
                    seen[key] = (view, metrics)
                view, metrics = seen[key]
                if not name.endswith("_free") and metrics["lost_words"]:
                    raise ArithmeticError("An offered quotation disappeared")
                if prior is not None and name in ("direct", "projection", "oracle", "oracle_free"):
                    if abs(prior[identity, "edit_" + name] - metrics["macro"]) > 1.0e-10:
                        raise ArithmeticError("Previous score drift")
                if name in SIMILARITY:
                    texts[name] = [doc.text(k) for k in view]
                observed.append(
                    dict(
                        part=part,
                        index=doc.i,
                        id=identity,
                        source=ref["source"],
                        method=name,
                        **dict(zip(("a", "b", "c"), key, strict=True)),
                        **metrics,
                    )
                )
            text.append(dict(id=identity, targets=ref["targets"], texts=texts))
            if i % 120 == 0:
                print(
                    part,
                    i,
                    len(observed),
                    len(errors),
                    round(time.perf_counter() - begin, 3),
                    flush=True,
                )
        text_file(part).write_bytes(orjson.dumps(text))
        write("subview_cases_" + group, observed)
        write("subview_intervals_" + group, errors)
    print(group, len(observed), len(errors), round(time.perf_counter() - begin, 3), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
