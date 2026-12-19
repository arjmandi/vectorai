"""Compare use of the residual budget on new independent scenes against the frozen prefix."""

import json
from contextlib import ExitStack

import numpy as np
import scene_codec
import style_code
from factor_lab import CAP, ROOT, clock, heads, isolated, persist, write_factor
from panel import docs
from product import PRIOR
from train_scene import extract

from common import save_csv, save_json, verify
from grade import weights
from hidden import PROJECTION, contextual
from innovation_run import path
from machine import observations, words
from phase_score import observe

INDICES = tuple(range(128, 144))
HOME = ROOT / "style"
PACKETS = ROOT / "tmp" / "style"


def independent(i):
    return next(d for d in docs(i) if d.order == "independent")


def read_prior():
    f = verify(PRIOR, json.loads((ROOT / "model.json").read_text())["sha256"])
    with np.load(f) as model:
        return dict(model)


def materialize(indices):
    sha = json.loads(open("results/shared.json").read())[PROJECTION.name]["sha256"]
    vocab = sorted({s for i in indices for s in independent(i).sentences()})
    start = clock()
    with np.load(verify(PROJECTION, sha)) as model:
        z = (contextual(vocab) - model["center"]) @ model["basis"]
    save_json(
        ROOT / "style-inputs.json",
        dict(distinct=len(vocab), encoder_s=clock() - start, indices=indices, projection=sha),
    )
    return dict(zip(vocab, z, strict=True))


def run(indices, pilot=False):
    PACKETS.mkdir(parents=True, exist_ok=True)
    HOME.mkdir(parents=True, exist_ok=True)
    lookup = None if pilot else materialize(indices)
    head, word = heads()
    model = read_prior()
    with ExitStack() as stack:
        direct = stack.enter_context(isolated("scene_codec", PRIOR))
        coded = stack.enter_context(isolated("style_code", PRIOR))
        coupled = stack.enter_context(isolated("factor_code"))
        for i in indices:
            dest = HOME / f"{i}.json"
            if dest.exists():
                continue
            d = independent(i)
            y = np.load(path(d.key)) if pilot else np.stack([lookup[s] for s in d.sentences()])
            truth = observations.prepare(d, word)
            results = {}
            for m, client in (
                ("factor_ode", coupled),
                ("prefix", direct),
                ("literal", coded),
                ("state", coded),
            ):
                start = clock()
                if m == "factor_ode":
                    wire, info = write_factor(y, head, word, "ode")
                elif m == "prefix":
                    wire, info = scene_codec.encode(*extract(y, head, model), CAP)
                else:
                    wire, info = style_code.encode(
                        y, *extract(y, head, model), model, int(m == "state"), CAP
                    )
                file = PACKETS / f"{i}-{m}.bin"
                entry = persist(file, wire, info, start)
                r = client.request(file.read_bytes())
                scores, _ = observe(r, truth)
                bad = np.flatnonzero((r["slots"] != truth.slots).any(1))
                first = (
                    [d.sentences()[bad[0]], words.decode(r["slots"][bad[:1]], word)[0]]
                    if len(bad)
                    else []
                )
                results[m] = dict(
                    **entry,
                    **scores,
                    sse=float(np.sum((y - r["z"]) ** 2)),
                    energy=float(np.sum(y**2)),
                    first=first,
                    read_s=float(r["read_s"]),
                    reader_peak=int(r["reader_peak"]),
                    solve_s=float(r["solve_s"]),
                )
            print(
                i,
                [
                    (m, s["strict"], s["clauses"], round(100 * np.sqrt(s["sse"] / s["energy"]), 2))
                    for m, s in results.items()
                ],
                flush=True,
            )
            save_json(dest, results)


def report():
    data = [json.loads((HOME / f"{i}.json").read_text()) for i in INDICES]
    w = weights(np.zeros(len(data)), 383810)
    scores = {}
    rows = []
    for m in data[0]:

        def col(key, m=m):
            return np.array([r[m][key] for r in data])

        for i, r in zip(INDICES, data, strict=True):
            f = verify(PACKETS / f"{i}-{m}.bin", r[m]["sha256"])
            assert f.stat().st_size == CAP
        scores[m] = dict(
            rrse=100 * np.sqrt((w @ col("sse")) / (w @ col("energy"))),
            clauses=100 * (w @ col("clauses")) / (w.sum(1) * 3780),
            verified=100 * (w @ col("strict")) / (w.sum(1) * 2520),
        )
        rows.append(
            dict(
                method=m,
                cap=CAP,
                positions=len(data) * 3780,
                questions=len(data) * 2520,
                **{
                    k: int(col(k).sum())
                    for k in (
                        "strict",
                        "facts",
                        "clauses",
                        "roles",
                        "negation",
                        "composition",
                        "kept",
                        "added",
                    )
                },
                rrse=scores[m]["rrse"][0],
                fit_s=col("fit_s").mean(),
                read_s=col("read_s").mean(),
                reader_peak=col("reader_peak").max(),
                writer_peak=col("writer_peak").max(),
            )
        )
    comps = []
    for metric in ("rrse", "clauses", "verified"):
        for key, rivals in [
            ("factor_ode", ("literal", "state", "prefix")),
            ("literal", ("prefix",)),
            ("state", ("prefix",)),
        ]:
            s = -1 if metric == "rrse" else 1
            stack = np.stack([scores[r][metric] for r in rivals])
            idx = (s * stack).argmax(0)
            best = stack[idx, np.arange(len(idx))]
            gain = s * (scores[key][metric] - best)
            lo, hi, a, b = np.quantile(gain[1:], [0.025, 0.975, 0.025 / 9, 1 - 0.025 / 9])
            comps.append(
                dict(
                    metric=metric,
                    method=key,
                    rival=rivals[idx[0]],
                    score=scores[key][metric][0],
                    best=best[0],
                    gain=gain[0],
                    lo=lo,
                    hi=hi,
                    adjusted_lo=a,
                    adjusted_hi=b,
                )
            )
    save_csv(ROOT / "style-scores.csv", rows)
    save_csv(ROOT / "style-comparisons.csv", comps)


if __name__ == "__main__":
    import sys

    if "pilot" in sys.argv:
        run([16], True)
    else:
        run(INDICES)
        report()
