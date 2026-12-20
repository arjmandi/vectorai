"""Planted responses for a dry run of the analysis. No reserved sources or predictions."""

import json
from copy import deepcopy

import numpy as np
from hop_choice import ARMS, DIRECT, RATES
from hop_report import DRAWS, FAMILY, PRIMARY, SEED, analyze
from hop_trial import receipt, verify_item
from qa_report import draws
from string_wire import KEYS, SETTINGS
from surface_fit import CACHE, ROOT

from common import save_json


def sample(meta, j, rate):
    source = dict(meta["source"])
    if j:
        source.update(group=7 if j == 1 else 9, i=9000 + j)
    n = source["n"]
    if source["steps"] != 2 or meta["source"]["i"] != 7:
        raise ValueError("Wrong pilot")

    def score(passed):
        x = int(passed)
        point = dict(
            a=7,
            b=8,
            token_f1=float(x),
            in_paragraph=1,
            exact=x,
            normalized=x,
            located=1,
            verified=x,
            possible=1,
            evidence=x,
            whole=x,
            levels=[x, x, 0],
        )
        return dict(
            n_steps=2,
            correct=n - 1 + x,
            pieces=n,
            possible=2,
            original=x,
            last=x,
            chain=x,
            steps=2 * x,
            supports=2 * x,
            all_supports=x,
            whole_chain=x,
            step_48=2 * x,
            step_112=2 * x,
            step_224=0,
            original_48=x,
            original_112=x,
            original_224=0,
            sse=1.0 - x,
            trace=[deepcopy(point) for _ in range(3)],
            peak=0,
            calls=0,
            read_s=0.0,
            solve_s=0.0,
            lex_s=0.0,
            qa_s=0.0,
            wall_s=0.0,
        )

    table = {}
    for key in ARMS:
        passed = (
            (key == "field" and j != 0)
            or (key == "single" and j < 2)
            or (key == "prior" and j == 2)
        )
        slot = score(passed)
        info = deepcopy(meta["packets"][key])
        slot["sha256"] = info.pop("sha256")
        v = slot["sse"]
        if key in KEYS:
            opts = [v + int(k != "valid") for k in SETTINGS]
        else:
            opts = [v]
        slot["write"] = dict(
            **info, sse=v, options=opts, setting="valid" if key in KEYS else "static"
        )
        table[key] = slot
    return dict(
        split="dev",
        pin="dry",
        rate=rate,
        cap=meta["cap"],
        source=source,
        selected=min(DIRECT, key=lambda k: table[k]["sse"]),
        teacher=score(True),
        wording=score(True),
        outcomes=table,
        energy=4.0,
        center=1.0,
        all_writes_s=0.0,
        encoder_s=0.0,
        total_s=0.0,
        writer_peak=0,
    )


def exercise(rate):
    path, folder = (
        ("hop-write.json", "hop-pilot") if rate == "fixed" else ("hop-lean-write.json", "hop-lean")
    )
    meta = json.loads((ROOT / path).read_text())
    samples = [sample(meta, i, rate) for i in range(3)]

    def verify(x):
        verify_item(x, meta["source"], "dev", rate, "dry", CACHE / folder)

    samples[0]["receipt"] = receipt(samples[0])
    verify(samples[0])
    rejected = {}
    for name in (
        "sha256",
        "level",
        "answer",
        "denominator",
        "overcharge",
        "choice",
        "missing",
        "pin",
        "selector",
        "altered",
        "position",
    ):
        bad = deepcopy(samples[0])
        field = bad["outcomes"]["field"]
        if name == "sha256":
            field["sha256"] = "0" * 64
        if name == "level":
            field["trace"][1]["levels"] = [0, 1, 1]
        if name == "answer":
            field["trace"][1]["verified"] = 1
        if name == "denominator":
            field["n_steps"] = 1
        if name == "overcharge":
            field["write"]["rate"]["padding"] += 1
        if name == "choice":
            field["write"]["setting"] = "raw"
        if name == "missing":
            del bad["outcomes"]["single"]
        if name == "pin":
            bad["pin"] = "wrong"
        if name == "selector":
            bad["selected"] = "field"
        if name == "altered":
            bad["encoder_s"] += 1.0
        if name == "position":
            field["trace"][0]["a"] = -1
        try:
            verify(bad)
        except (ValueError, AssertionError) as err:
            rejected[name] = str(err) or err.__class__.__name__
        else:
            raise ValueError("Accepted planted failure " + name)
    rows, audit = analyze(samples, rate)
    w = draws([7, 7, 9], SEED + RATES.index(rate))
    if w.shape != (DRAWS + 1, 3) or not np.array_equal(w[:, 0], w[:, 1]):
        raise ValueError("Cluster pairing changed")
    by = {r["method"]: r for r in rows["summary"]}
    x = by["field"]
    if (
        x["n_steps"] != 6
        or x["steps"] != 4
        or x["step_112"] != 4
        or x["step_224"] != 0
        or not np.isclose(x["zoom_mean"], 100 * 4 / 9)
    ):
        raise ValueError("Wrong nested denominator")
    if (
        by["selector"]["steps"] != 6
        or len(rows["comparisons"]) != len(PRIMARY)
        or audit["family"] != FAMILY
    ):
        raise ValueError("Wrong family or selector")
    contrast = next(z for z in rows["comparisons"] if z["metric"] == "steps")
    # Group A has one loss among two records. Group B has none.
    # AA gives -50, AB -100/3 and BB 0. No row bootstrap can give exactly these weights.
    delta = -100 * w[:, 0] / w.sum(1)
    if (
        not np.allclose([contrast[k] for k in ("gain", "lo", "hi")], [-100 / 3, -50, 0])
        or len(np.unique(delta[1:])) != 3
    ):
        raise ValueError("Wrong paired intervals")
    return dict(
        rate=rate,
        bytes=meta["cap"],
        grouped_limits=contrast,
        draws=DRAWS,
        packets_checked=len(ARMS),
        rejected=rejected,
    )


if __name__ == "__main__":
    result = [exercise(k) for k in RATES]
    save_json(ROOT / "hop-dry.json", dict(planted=True, checks=result))
    print("planted", len(result), len(result[0]["rejected"]))
