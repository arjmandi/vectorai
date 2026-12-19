"""Frozen independent evaluation of projected and unprojected prototype attention."""

import hashlib
import json
from contextlib import ExitStack

import numpy as np
from completion_code import METHODS, TEMPS, Map, encode, solve
from exchange_run import ORDERS as EARLIER
from exchange_run import documents
from factor_lab import CAP, ROOT, clock, fc, heads, isolated, law, persist, write_factor
from held import check
from scene_codec import encode as pack_product
from style import PRIOR, independent, read_prior
from train_scene import extract

from common import save_json, verify
from hidden import PROJECTION, contextual
from interaction_gap import gains
from machine import observations, words
from phase_score import compare, observe, oracle

INDICES = tuple(range(208, 224))
ORDERS = (*EARLIER, "independent")
DATA = ROOT / "completion"
PACKETS = ROOT / "tmp" / "completion"
DYNAMIC = ("ode", "frozen_mass", "relaxed")


def panel(i):
    yield from documents(i)
    yield independent(i)


def fit(y, head, w, prior):
    t = clock()
    init, meta = write_factor(y, head, w, "linear")
    grid, ids, coef, _ = fc.read(init)
    x = law.A * grid.expand(ids, coef)
    mapper = Map(grid, ids, x, prior)
    base = clock() - t
    for m in METHODS:
        start = clock()
        trials = []
        best = None
        for temp in TEMPS[:1] if m in ("identity", "nearest") else TEMPS:
            for d, z in mapper.trace(m, temp, steps=16):
                value = float(np.sum((y - z) ** 2))
                trials.append([temp, d, value])
                if best is None or value < best[0]:
                    best = value, temp, d
        loss, temp, d = best
        wire = encode(init, m, temp, d)
        sec = clock() - start + base
        assert wire[32:] == init[32:]
        info = dict(**meta, temperature=temp, depth=d, selection_sse=loss, trials=trials)
        yield m, wire, info, sec, mapper
    t = clock()
    packet, info = pack_product(*extract(y, head, prior), CAP)
    yield "product", packet, info, clock() - t, None


def audit(y, z, mapper, temp, depth):
    proj = mapper.project(y)
    exact = Map(mapper.g, mapper.ids, proj, read_prior())
    ideal = next(exact.trace("ode", temp, steps=16, depths=(depth,)))[1]
    result = {}
    for m, x, start, op in [("ideal", ideal, proj, exact), ("wire", z, mapper.z, mapper)]:
        row = gains(y, x, op.project)
        row["slope"] = float(2 * np.sum((y - start) * op.field(start, temp)))
        row["initial_sse"] = float(((y - start) ** 2).sum())
        deviation = np.linalg.norm(op.project(x) - start)
        assert deviation < 1.0e-7
        row["drift"] = float(deviation)
        result[m] = row
    return result


def grade(d, y, head, w, prior, clients, cache):
    out = {}
    truth = observations.prepare(d, w)

    def score(key, r, entry):
        stats, pred = observe(r, truth)
        bad = np.flatnonzero((r["slots"] != truth.slots).any(1))
        if len(bad):
            stats["word_failure"] = [d.sentences()[bad[0]], words.decode(r["slots"][bad[:1]], w)[0]]
        wrong = np.flatnonzero(~pred.verified)
        if len(wrong):
            j = wrong[0]
            q = truth.questions[j]
            stats["fact_failure"] = [
                q.question,
                q.answer,
                str(pred.values[j]),
                [d.sentences()[u] for u in q.support],
            ]
        if d.order in ("original", "shuffled"):
            cache[key] = pred
        elif d.order in ("mixed", "edited"):
            mask = np.repeat(d.edits, 6)
            stats["pairs"] = compare(cache[key], pred, mask)
            stats["unchanged"] = compare(cache[key], pred, ~mask)
        out[key] = dict(
            **entry,
            **stats,
            read_s=float(r["read_s"]),
            reader_peak=int(r.get("reader_peak", 0)),
            solve_s=float(r["solve_s"]),
            sse=float(np.sum((y - r["z"]) ** 2)),
            energy=float(np.sum(y**2)),
        )

    score("teacher", oracle(y, head, w), {})
    for key, wire, meta, elapsed, mapper in fit(y, head, w, prior):
        dest = PACKETS / d.key / key
        entry = persist(dest, wire, meta, clock() - elapsed)
        reader = clients["product" if key == "product" else "field"]
        blob = verify(dest, entry["sha256"]).read_bytes()
        assert len(blob) == CAP and not any(blob[CAP - entry["padding"] :])
        r = reader.request(blob)
        score(key, r, entry)
        if "selection_sse" in entry:
            np.testing.assert_allclose(
                entry["selection_sse"], out[key]["sse"], rtol=1.0e-9, atol=1.0e-9
            )
        if key in ("ode", "relaxed"):
            ref = solve(blob, prior, 32)
            out[key]["audit"] = check(ref, r, truth, head, w)
        if key == "ode":
            out[key]["geometry"] = audit(y, r["z"], mapper, entry["temperature"], entry["depth"])
    return out


def main():
    DATA.mkdir(exist_ok=True, parents=True)
    head, w = heads()
    model = read_prior()
    vocab = sorted({s for i in INDICES for d in panel(i) for s in d.sentences()})
    sha = json.loads(open("results/shared.json").read())[PROJECTION.name]["sha256"]
    start = clock()
    with np.load(verify(PROJECTION, sha)) as projection:
        z = (contextual(vocab) - projection["center"]) @ projection["basis"]
    lookup = dict(zip(vocab, z, strict=True))
    info = ROOT / "completion-inputs.json"
    if not info.exists():
        save_json(
            info,
            dict(distinct=len(vocab), encoder_s=clock() - start, indices=INDICES, projection=sha),
        )
    with ExitStack() as stack:
        clients = dict(
            product=stack.enter_context(isolated("scene_codec", PRIOR)),
            field=stack.enter_context(isolated("completion_code", PRIOR)),
        )
        for i in INDICES:
            dest = DATA / f"{i}.json"
            if dest.exists():
                continue
            data = {}
            cache = {}
            for d in panel(i):
                y = np.stack([lookup[s] for s in d.sentences()])
                outcomes = grade(d, y, head, w, model, clients, cache)
                if d.order in ("edited", "mixed"):
                    assert outcomes["teacher"]["pairs"]["changed"] == 252
                data[d.order] = dict(
                    outcomes=outcomes,
                    target_sha=hashlib.sha256(y.tobytes()).hexdigest(),
                    sentence_sha=hashlib.sha256("\n".join(d.sentences()).encode()).hexdigest(),
                )
                p = outcomes["ode"]["geometry"]["wire"]
                print(
                    i,
                    d.order,
                    round(clock() - start, 1),
                    round(p["missed"], 2),
                    [
                        round(outcomes[t]["sse"], 2)
                        for t in ("ode", "relaxed", "once", "free", "repeat", "product")
                    ],
                    flush=True,
                )
            save_json(dest, data)


if __name__ == "__main__":
    main()
