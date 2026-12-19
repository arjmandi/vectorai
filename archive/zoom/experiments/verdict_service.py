"""Persist choice, purchase order and receipt before opening evaluation grades."""

import json
from time import perf_counter

import numpy as np

from src.beacon import require
from src.beacon_record import PANELS as ORIGINAL
from src.beacon_record import digest
from src.chime_fit import Observation
from src.crossing import MAIN
from src.data import CACHE
from src.fusion import Decision
from src.native import extension
from src.opportunity_net import distribution
from src.velocity_store import check_seals
from src.verdict_policy import ORDER, PANELS, Answer, serve, settings

from .beacon_grade import observed, predictions, single
from .beacon_select import frozen
from .chime_fit import recover
from .common import write
from .crossing_service import observe, source
from .fusion_test import rules
from .reader_replay import records
from .value_read import models
from .verdict_select import PATH

HOME = CACHE / "verdict"


def capture(panel):
    if panel in ORIGINAL:
        values = single(panel)
        y = observed(panel, values)
        raw = predictions(panel, values, y)
        return y, raw, dict(input_sha=values["open_sha"], paid_sha=values["full_sha"])
    y, raw, _, _ = observe(panel)
    return (
        y,
        raw,
        dict(input_sha=digest(source(panel, "input")), paid_sha=digest(source(panel, "paid"))),
    )


def restore(data, logs, y, ids):
    panel = data["panel"]
    path = HOME / (panel + ".npz")
    require(
        digest(path) == data["action_sha"]
        and int(data["n"]) == PANELS[panel]
        and int(data["policies"]) == len(ORDER)
        and all(ids[k] == data[k] for k in ids),
        "Wrong acquisition context",
    )
    old = {t["method"]: t for t in logs if t["panel"] == panel}
    require(tuple(old) == ORDER, "Missing or reordered log")
    out = {}
    with np.load(path, allow_pickle=False) as t:
        require(set(t) == {"mask", "trace", "billed", "code"}, "Unexpected receipt fields")
        mask, trace, billed, code = (t[k] for k in ("mask", "trace", "billed", "code"))
    require(
        mask.shape == trace.shape == billed.shape == code.shape == (len(ORDER), PANELS[panel]),
        "Incorrect record dimensions",
    )
    for j, key in enumerate(ORDER):
        ans = Answer(Decision(mask[j], trace[j], billed[j]), code[j]).checked(y)
        require(
            all(
                str(old[key][k]) == str(v)
                for k, v in ans.summary(panel, key, 0.0).items()
                if k != "seconds"
            ),
            "Different answer or work",
        )
        out[key] = ans
    return out


def persist(panel, y, answers, logs, ids, timing):
    path = HOME / (panel + ".npz")
    HOME.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        path,
        code=np.stack([a.code for a in answers.values()]),
        **{
            k: np.stack([getattr(a.act, k) for a in answers.values()])
            for k in ("mask", "trace", "billed")
        },
    )
    data = dict(
        panel=panel,
        n=len(y["question"]),
        policies=len(answers),
        **ids,
        action_sha=digest(path),
        **timing,
    )
    restore(data, logs, y, ids)
    return data


def main():
    check_seals(
        "VERDICT-PLAN",
        "VERDICT-SELECT-CODE",
        "VERDICT-SELECT",
        "VERDICT-SERVICE-CODE",
        "BEACON-FIT",
        "CHIME-FIT",
        "FUSION-SELECT",
        "VALUE_MODELS",
        "VALUE_SELECTION",
    )
    plan = settings(json.loads(PATH.read_text()))
    old = {
        v["panel"]: v
        for file in ("fusion_actions", "crossing_actions")
        for v in records(file)
        if v["method"] == MAIN
    }
    charge = next(g for tag, g in rules() if g.family + "_" + tag == MAIN)
    base = frozen()
    classifier = recover()
    neural = models("8-4694")
    extension("verdict")
    inventory = []
    rows = []
    for panel in PANELS:
        y, raw, ids = capture(panel)
        t = perf_counter()
        law = distribution(neural, y, 8).verify()
        a = perf_counter()
        est = base(y)
        b = perf_counter()
        view = Observation(y, {}, classifier)
        c = perf_counter()
        ops, logs = serve(panel, y, raw, est, law, plan, view, charge)
        now = logs[ORDER.index(MAIN)]
        require(
            all(str(now[k]) == v for k, v in old[panel].items() if k != "seconds"),
            "Previous clock changed",
        )
        times = dict(neural_seconds=a - t, tree_seconds=b - a, features_seconds=c - b)
        data = persist(panel, y, ops, logs, ids, times)
        inventory.append(data)
        rows.extend(logs)
        print(panel, len(logs), data["action_sha"], round(perf_counter() - t, 3), flush=True)
    write("verdict_service", inventory)
    write("verdict_actions", rows)


if __name__ == "__main__":
    main()
