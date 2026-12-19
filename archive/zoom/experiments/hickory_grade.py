"""Reconstruct selected quotations, verify every address and join reference content here."""

import csv
import json
import sys
import time

import numpy as np
import orjson

from src.data import RESULTS
from src.overview import tokens
from src.quotations import protect
from src.velocity_store import check_seals

from .edit_build import get
from .hickory_fit import AREA, digest
from .hickory_select import CHOICE, OLD_NAMES, PLANS
from .ladder_data import NEW, ROOT
from .ladder_views import LEVELS, sheets
from .subview_data import parts

GRADE = RESULTS / "hickory_grades.npz"
EMBED = (
    "primary",
    "independent",
    "regression",
    *OLD_NAMES,
    "same_independent",
    "same_uniform",
    "pure",
)
METRICS = (
    *LEVELS,
    "lost_words",
    "words_0",
    "words_1",
    "words_2",
    "partial",
    "runs",
    "extended_outside_fragment",
)
KEYS = ("oracle", "oracle_free")


def local(part):
    return AREA / f"wording-{part}.json"


def compare(npz, expected):
    with np.load(npz) as f:
        if set(f.files) != set(expected) or any(
            not np.array_equal(f[k], v) for k, v in expected.items()
        ):
            raise ArithmeticError("Different numerical records")


def locked():
    check_seals(
        "HICKORY-SELECTION",
        "HICKORY-PLANS",
        "HICKORY-GRADE-CODE",
        "HICKORY-PLAN",
        "HICKORY-FIT-PLAN",
        "EDIT_BUILD",
    )
    with np.load(PLANS) as f:
        methods = f["methods"].tolist()
        if methods != [*json.loads(CHOICE.read_text())["methods"], *OLD_NAMES] or f[
            "choice"
        ].item() != digest(CHOICE):
            raise ArithmeticError("Different selection")
        mapping = {}
        for p, i, ident, x in zip(f["part"], f["index"], f["id"], f["paths"], strict=True):
            plans = dict(zip(methods, map(tuple, x.tolist()), strict=True))
            mapping.setdefault(str(p), []).append((int(i), str(ident), plans))
    if list(mapping) != [*NEW, *parts()] or sum(map(len, mapping.values())) != 2139:
        raise ArithmeticError("Missing or repeated source")
    return mapping, methods


def prior_scores():
    keys = {}
    for group in ("older", "remaining"):
        with (RESULTS / f"subview_cases_{group}.csv").open() as f:
            for x in csv.DictReader(f):
                if x["method"] in (*OLD_NAMES, *KEYS):
                    key = (x["part"], x["id"], x["method"])
                    if key in keys:
                        raise ArithmeticError("Repeated comparison")
                    keys[key] = np.array([float(x[t]) for t in LEVELS])
    if len(keys) != 2139 * (len(OLD_NAMES) + len(KEYS)):
        raise ArithmeticError("Incomplete prior scores")
    return keys


def separate(ids):
    if len(ids) != len(set(ids)):
        raise ArithmeticError("Repeated paper")
    training = set()
    for part in ("fit", "dev"):
        with (RESULTS / f"edit_build_{part}.csv").open() as f:
            for row in csv.DictReader(f):
                if row["id"] in training:
                    raise ArithmeticError("Training papers overlap")
                training.add(row["id"])
    if len(training) != 1263 + 384 or training.intersection(ids):
        raise ArithmeticError("Overlapping panels")


def measure(doc, row, ref, plans, prior):
    doc.target = [tokens(s) for s in ref["targets"]]
    y = [np.array([doc.quick(j, v) for v in group]) for j, group in enumerate(row.views)]
    plans = dict(plans, oracle=row.paths.best(y), oracle_free=row.paths.best(y, True))
    guard = protect(doc.words)
    seen = {}
    values = []
    texts = {}
    for name, key in plans.items():
        if len(key) != 3 or any(k < 0 or k >= n for k, n in zip(key, row.paths.size, strict=True)):
            raise ValueError("Invalid vertex")
        if key not in seen:
            view = row.unpack(key)
            if any(guard.scope.omitted(level) for level in view):
                raise ArithmeticError("Unprotected qualification")
            record = doc.metrics(view, ref["body"])
            if not np.allclose(
                [record[t] for t in LEVELS],
                [v[k] for v, k in zip(y, key, strict=True)],
                rtol=0,
                atol=1.0e-10,
            ):
                raise ArithmeticError("Scoring and displayed views differ")
            seen[key] = (view, record)
        view, record = seen[key]
        if not name.endswith("_free") and record["lost_words"]:
            raise ArithmeticError("Words disappeared")
        if name in (*OLD_NAMES, *KEYS):
            old = prior.pop((row.part, row.identifier, name))
            if not np.allclose([record[t] for t in LEVELS], old, rtol=0, atol=1.0e-10):
                raise ArithmeticError("Earlier scores changed")
        if name in EMBED:
            texts[name] = [doc.text(level) for level in view]
        values.append([record[k] for k in METRICS])
    return list(plans.values()), values, texts


def run(verify):
    mapping, methods = locked()
    separate([ident for group in mapping.values() for _, ident, _ in group])
    prior = prior_scores()
    begin = time.perf_counter()
    labels = []
    cases = []
    choices = []
    ids = []
    for part, plans in mapping.items():
        refs = orjson.loads((ROOT / f"held-{part}.json").read_bytes())
        wording = []
        for doc, ref, (i, ident, paths) in zip(sheets(part), refs, plans, strict=True):
            row = get(part, i, True)
            if i != doc.i or not row.identifier == ident == doc.identifier == ref["id"]:
                raise ValueError("Different manuscript")
            plan, values, texts = measure(doc, row, ref, paths, prior)
            cases.append(values)
            choices.append(plan)
            ids.append(ident)
            labels.append(part)
            wording.append(dict(id=ident, targets=ref["targets"], texts=texts))
        body = orjson.dumps(wording)
        if verify or local(part).exists():
            if body != local(part).read_bytes():
                raise ArithmeticError("Excerpt content changed")
        else:
            local(part).write_bytes(body)
        print(part, len(cases), round(time.perf_counter() - begin, 3), flush=True)
    if prior:
        raise ArithmeticError("Missing prior score verification")
    result = dict(
        plans=digest(PLANS),
        methods=[*methods, *KEYS],
        id=ids,
        part=labels,
        metrics=METRICS,
        values=np.array(cases, float),
        paths=np.array(choices, "i"),
        text_hash=[digest(local(p)) for p in mapping],
    )
    if verify or GRADE.exists():
        compare(GRADE, result)
    else:
        np.savez_compressed(GRADE, **result)
    print("verified" if verify else "written", len(cases), digest(GRADE), flush=True)


if __name__ == "__main__":
    run({"export": False, "verify": True}[sys.argv[1]])
