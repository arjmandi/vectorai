"""Training-only GPU equality check before concurrent alternatives on the sealed panel."""

from time import perf_counter

import mlx.core as mx
import numpy as np

from src.folio_build import timed
from src.folio_handles import references
from src.folio_reader import prefill
from src.folio_run import device
from src.velocity_live import answer, tile
from src.velocity_store import check_seals
from src.velocity_window import LIVE, Service, compare_row, individual, rebuild, replay

from .velocity_one import read_tails, training
from .velocity_select import load_models, write


def test_run(net, banks, tails, q, models, data):
    if not (
        q.number == 0
        and len(banks) == 36
        and all(b.length == q.prefix and b.offset == q.prefix and not b.packed for b in banks)
        and list(map(len, tails)) == q.length.tolist()
    ):
        raise ValueError("Check calibration pilot")
    output = []
    probe = set()
    for spec in LIVE:
        gates = models[spec.method]
        law = rebuild(data, spec)
        expected, debit = replay(q, spec, gates, law)
        start = perf_counter()
        serving = Service(spec, gates, law, len(tails))
        penalty = perf_counter() - start
        inspect = spec.method not in probe
        if inspect:
            probe.add(spec.method)
            reference = individual(q, gates)
        scores, actual = [], []
        for i, tok in enumerate(tails):
            (z, row), dt = timed(answer, net, banks, tok, serving)
            changed, gap, error = compare_row(dict(row, logits=z), expected[i])
            scores.append(len(row["scores"]))
            actual.append(
                dict(depth=row["stop"], changed=changed, drift=gap, confidence=error, seconds=dt)
            )
        billed = serving.check()
        if billed != debit:
            raise ArithmeticError("Disagreement on exposure")
        full = forecast = score = 0.0
        swapped = 0
        diagnostic = 0.0
        if inspect:
            for i, tok in enumerate(tails):
                (y, all_data), dt = timed(answer, net, banks, tok, serving, inspect=True)
                diagnostic += dt
                full = max(full, float(np.max(np.abs(q.final[i] - y))))
                forecast = max(
                    forecast, float(np.max(np.abs(reference.logits[i] - all_data["forecasts"])))
                )
                score = max(score, float(np.max(np.abs(reference.scores[i] - all_data["scores"]))))
                swapped += int(y.argmax() != q.final[i].argmax())
                swapped += int(
                    np.sum(reference.selected[i] != np.argmax(all_data["forecasts"], axis=1))
                )
        output.append(
            dict(
                policy=spec.name,
                article=0,
                n=len(tails),
                exposure=billed,
                exits=sum(t["depth"] < 36 for t in actual),
                depth=sum(t["depth"] for t in actual),
                reads=sum(scores),
                skipped=scores.count(0),
                changed=sum(v["changed"] for v in actual),
                drift=max(v["drift"] for v in actual),
                confidence=max(v["confidence"] for v in actual),
                account=penalty,
                seconds=sum(v["seconds"] for v in actual),
                diagnostic=diagnostic,
                offered=8 * len(tails) if inspect else 0,
                swaps=swapped,
                forecast=forecast,
                score=score,
                full=full,
            )
        )
    start = perf_counter()
    y = []
    for t in tails:
        v = tile(net, banks, t)
        mx.eval(v)
        y.append(np.asarray(v))
    elapsed = perf_counter() - start
    y = np.stack(y)
    ref = q.small[:, -1]
    ctrl = dict(
        n=len(tails),
        elapsed=elapsed,
        drift=float(np.abs(y - ref).max()),
        changed=int((y.argmax(1) != ref.argmax(1)).sum()),
    )
    return output, ctrl


def verify(results, ctrl):
    if not (ctrl["drift"] <= 1e-7 and ctrl["changed"] == 0):
        raise ArithmeticError("Inspect full tile")
    if len(results) != len(LIVE):
        raise ArithmeticError("Incomplete panel")
    for x, spec in zip(results, LIVE, strict=True):
        if not (
            x["policy"] == spec.name
            and x["n"] == ctrl["n"]
            and x["changed"] == x["swaps"] == 0
            and all(0 <= x[k] <= 1e-7 for k in ("confidence", "drift", "forecast", "score", "full"))
            and x["exposure"] <= spec.risk + 1e-13
        ):
            raise ArithmeticError("Inspect drift " + spec.name)


def main():
    check_seals("VELOCITY-TRAIN", "VELOCITY-ONE", "VELOCITY-LIVE-CODE")
    models, _ = load_models()
    data = read_tails()
    (q,) = training(0, 1)
    net, opening = device()
    pair = references("train")[0]
    doc = pair.open()
    banks, writer = timed(prefill, net, doc.prefix)
    tails = pair.requests()["tails"]
    print("ready", len(doc.prefix), len(tails), round(writer, 3), flush=True)
    (report, control), elapsed = timed(test_run, net, banks, tails, q, models, data)
    control.update(opening=opening, writing=writer, testing=elapsed, peak=mx.get_peak_memory())
    write("on_device", report)
    write("on_tile", [control])
    verify(report, control)
    print("device verified", len(report), len(tails), round(elapsed, 3), flush=True)


if __name__ == "__main__":
    main()
