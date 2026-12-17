"""Fit aligned preference, attention and sensitivity predictors on the earlier calibration split."""

import json
import time

import numpy as np

from src.data import RESULTS
from src.hickory_loss import LOSSES, ROUNDS, Chain, features, fit, stack, weights
from src.orchid import HOME, STAGES, ensure, path, read_probe, signature
from src.orchid_model import ORDER, extend, level_values
from src.orchid_model import stack as descriptor_stack
from src.velocity_store import check_seals

from .common import write
from .edit_build import labeled
from .edit_data import FIT
from .hickory_fit import model_path as previous
from .rooted_data import tab


def ledger(stage):
    check_seals(
        "EDIT_BUILD",
        "HICKORY-CORE",
        "HICKORY-LOSS",
        "ORCHID-PLAN",
        "ORCHID-DEVICE",
        "ORCHID-FIT-PLAN",
        "ORCHID-INPUTS-" + stage.upper(),
        "ORCHID-OBS-" + stage.upper(),
        "ORCHID-FIT-CODE",
    )
    items = tab("orchid_capture_" + stage)
    prompts = tab("orchid_inputs_" + stage)
    ensure(len(items) == len(prompts) == STAGES[stage])
    mapping = {}
    for s, row in zip(prompts, items, strict=True):
        ensure(all(s[k] == row[k] for k in s) and row["stage"] == stage)
        key = (row["part"], int(row["index"]))
        ensure(key not in mapping)
        mapping[key] = row
    return mapping


def extra(record, r):
    n = record.paths.size
    ensure(
        (record.part, record.i) == (r["part"], int(r["index"]))
        and n == tuple(int(r[k]) for k in ("short", "medium", "long"))
    )
    f = path(record.part, record.i, "field")
    ensure(signature(f) == r["values"])
    *_, count, length = read_probe(r)
    with np.load(f) as z:
        return level_values(n, z["features"], count, length, z["logits"], record.identifier)


def observations(records, records_by_id):
    common = stack([features(r) for r in records])
    context = descriptor_stack([extra(r, records_by_id[r.part, r.i]) for r in records])
    ensure(common.shape[1] == 445 and len(common) == len(context[-1]))
    return common, context


def model(kind, loss):
    ensure(kind in ORDER and loss in LOSSES)
    if kind == "context":
        return previous("design", loss)
    return HOME / ("model-" + kind + "-" + loss + ".txt")


def old_models():
    check_seals("HICKORY-FIT")
    return {r["loss"]: r for r in tab("hickory_fit") if r["law"] == "design"}


def estimates():
    check_seals("ORCHID-FITTED", "ORCHID-FIT-CODE")
    rows = tab("orchid_fit")
    ensure([(a["kind"], a["loss"]) for a in rows] == [(k, loss) for k in ORDER for loss in LOSSES])
    return {(r["kind"], r["loss"]): r["sha"] for r in rows}


def fetch(kind, loss, check):
    import lightgbm as lgb

    p = model(kind, loss)
    ensure(signature(p) == check)
    return lgb.Booster(model_file=str(p))


def learn(k, loss, chain, x, y, prior, restart):
    location = model(k, loss)
    marker = location.with_suffix(".json")
    if k != "context" and marker.exists():
        r = json.loads(marker.read_bytes())
        ensure(
            r["input"] == restart
            and r["kind"] == k
            and r["loss"] == loss
            and r["sha"] == signature(location)
        )
        return r
    begin = time.perf_counter()
    if k == "context":
        m = fetch(k, loss, prior[loss]["sha256"])
    else:
        m = fit(x, y, chain, loss, threads=1)
        tmp = location.with_suffix(".incomplete")
        m.save_model(str(tmp))
        tmp.replace(location)
    run = time.perf_counter() - begin
    dig = signature(location)
    v = m.predict(x, num_threads=1, raw_score=True)
    again = fetch(k, loss, dig).predict(x, num_threads=1, raw_score=True)
    ensure(np.array_equal(v, again))
    err = v - y
    risk = float(err @ chain.gradient(err, loss) / (2 * chain.n))
    ensure(np.isfinite(risk) and risk >= -1.0e-10)
    r = dict(
        kind=k,
        loss=loss,
        papers=chain.n,
        views=len(y),
        features=x.shape[1],
        steps=ROUNDS[-1],
        loaded=int(k == "context"),
        seconds=run,
        risk=risk,
        sha=dig,
        bytes=location.stat().st_size,
        input=restart,
    )
    if k == "context":
        ensure(abs(risk - float(prior[loss]["risk"])) < 1.0e-7)
    else:
        tmp = marker.with_suffix(".payload")
        tmp.write_text(json.dumps(r))
        tmp.replace(marker)
    return r


def run():
    begin = time.perf_counter()
    receipts = ledger("fit")
    records, labels = zip(*labeled(FIT), strict=True)
    ensure(len(records) == 1263 and len(set(t.identifier for t in records)) == 1263)
    y = stack(labels)
    ensure(y.shape == (106131,))
    chain = Chain.from_laws([weights(r, "design") for r in records])
    ensure(np.count_nonzero(np.concatenate(chain.p)) == 98584)
    base, more = observations(records, receipts)
    elapsed = time.perf_counter() - begin
    print("prepared", elapsed, base.shape, [z.shape for z in more], flush=True)
    restart = signature(RESULTS / "orchid_capture_fit.csv")
    stats = []
    prior = old_models()
    for k in ORDER:
        x = extend(base, more, k)
        for loss in LOSSES:
            r = learn(k, loss, chain, x, y, prior, restart)
            print(k, loss, r["seconds"], r["features"], r["risk"], flush=True)
            stats.append(r)
        del x
    write("orchid_fit", stats)
    write(
        "orchid_fit_cost",
        [
            dict(
                papers=1263,
                training=len(y),
                prepare=elapsed,
                elapsed=time.perf_counter() - begin,
                compute=sum(r["seconds"] for r in stats if not r["loaded"]),
                new_bytes=sum(r["bytes"] for r in stats if not r["loaded"]),
            )
        ],
    )
    print("verified", len(stats))


if __name__ == "__main__":
    run()
