"""Persist the final selected addresses and quotes before accessing any answer labels."""

import json
from time import perf_counter

import numpy as np

from src.beacon import require
from src.beacon_record import digest
from src.data import CACHE
from src.fusion import Decision
from src.tilt_trial import ORDER, plan, serve
from src.velocity_store import check_seals
from src.verdict_policy import PANELS, Answer

from .beacon_select import frozen
from .chime_fit import recover
from .common import write
from .reader_replay import records
from .tilt_select import PATH, model
from .value_read import models
from .verdict_service import capture
from .verdict_service import restore as older

HOME = CACHE / "tilt"


def persist(panel, answers):
    HOME.mkdir(exist_ok=True, parents=True)
    loc = HOME / (panel + ".npz")
    np.savez_compressed(
        loc,
        code=np.stack([a.code for a in answers.values()]),
        **{k: np.stack([getattr(a.act, k) for a in answers.values()]) for k in ("mask", "trace")},
    )
    return digest(loc)


def restore(data, logs, y, ids):
    from src.beacon import full_fees
    from src.beacon_field import POWERS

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
        require(set(t) == {"mask", "trace", "code"}, "Unexpected receipt fields")
        mask, trace, code = (t[k] for k in ("mask", "trace", "code"))
    require(
        mask.shape == trace.shape == code.shape == (len(ORDER), PANELS[panel]),
        "Incorrect record dimensions",
    )
    fees = full_fees(y)
    for j, key in enumerate(ORDER):
        billed = (fees * ((mask[j, :, None] & POWERS) > 0)).sum(1)
        ans = Answer(Decision(mask[j], trace[j], billed), code[j]).checked(y)
        require(
            all(
                str(old[key][k]) == str(v)
                for k, v in ans.summary(panel, key, 0.0).items()
                if k != "seconds"
            ),
            "Different answer or work",
        )
        alias = old[key]["obtained"]
        if alias not in ("fallback", "archive", "run"):
            require(
                alias in out
                and np.array_equal(ans.act.trace, out[alias].act.trace)
                and np.array_equal(ans.code, out[alias].code),
                "Different repeated setting",
            )
        out[key] = ans
    return out


def main():
    check_seals(
        "TILT-PLAN",
        "TILT-DIAGNOSTIC",
        "TILT-SELECT-CODE",
        "TILT-SELECT",
        "TILT-SERVICE-CODE",
        "VERDICT-SERVICE",
        "VERDICT-SERVICE-CODE",
        "BEACON-FIT",
        "CHIME-FIT",
        "VALUE_MODELS",
    )
    chosen = plan(json.loads(PATH.read_text()))
    old = records("verdict_actions")
    estimator = frozen()
    classifier = recover()
    neural = models("8-4694")
    inventory = []
    rows = []
    for previous in records("verdict_service"):
        panel = previous["panel"]
        y, raw, ids = capture(panel)
        known = older(previous, old, y, ids)
        t = perf_counter()
        x = model(y, estimator, classifier, neural)
        begin = perf_counter()
        answers, log = serve(panel, x, chosen, raw, known)
        charged = perf_counter() - begin
        commit = persist(panel, answers)
        meta = dict(
            panel=panel,
            n=len(raw),
            policies=len(answers),
            **ids,
            action_sha=commit,
            forecast_seconds=begin - t,
            service_seconds=charged,
            runs=sum(z["obtained"] == "run" for z in log),
        )
        restore(meta, log, y, ids)
        inventory.append(meta)
        rows.extend(log)
        print(panel, len(log), meta["runs"], commit, round(perf_counter() - t, 3), flush=True)
        del x, answers, known, raw
    require(tuple(t["panel"] for t in inventory) == tuple(PANELS), "Missing panel")
    write("tilt_service", inventory)
    write("tilt_actions", rows)


if __name__ == "__main__":
    main()
