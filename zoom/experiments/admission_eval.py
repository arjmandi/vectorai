"""Masked replay of the finite-response readers on full novels. Hindsight is audit only."""

import argparse
import json
import time

import numpy as np

from src.admission_proof import certificate, quotas
from src.admission_values import Book, revealed
from src.conditional import fuse
from src.reading_budget import log_wait

from .admission_select import CASES, POLICY, RADII, Chapter, reading
from .admission_verify import independent
from .bid_data import Review
from .bid_fit import Sensor
from .common import write
from .conditional_fit import Inference, ensemble
from .fragment_fit import prediction, rows
from .hop_data import titles


def controls(d, net, tree):
    """The actual earlier direct methods, including their original validation choices."""
    fee = d.fee
    shift = log_wait(d.words, 1024)
    for name in ("full", "full_large"):
        score = np.load(prediction(name, d.j)).astype("d")
        yield name, score - shift, np.full(fee.shape, name != "full")
    old = Review(d.j, net)
    assert np.array_equal(old.ids, d.ids) and np.array_equal(old.fee, fee)
    conditional = Inference(tree, old, rows(d.j, "full"))
    planner = old.planner("feedback")
    prior = planner.purchase(planner.gain("whole"), 4)
    yield "quarter_local", old.revise(prior, "feedback", "feedback") / 1.25 - shift, prior
    half = planner.purchase(planner.gain("count"), 2)
    temp = old.revise(half, "feedback", "feedback")
    later = planner.purchase(planner.gain("count", temp), 4, half)
    for key, mask in [("quarter_blend", half | later), ("full_blend", np.ones_like(half))]:
        feedback = old.revise(mask, "feedback", "feedback")
        response = conditional.predict(mask, "observed", "16")
        yield key, fuse(response, feedback, mask, "all", 0.5) - shift, mask


def quality(d, show, mask, mode, name):
    caps, nested = CASES[mode]
    quotas(d.words, caps, show, nested)
    for subset in ("primary", "hop4", "distant", "corrected", "denominator"):
        if subset not in d.groups or not d.groups[subset].any():
            continue
        x = d.assess(show, subset)
        dropped = np.zeros_like(x["complete"])
        dropped[1:] = (show[:, :-1] & ~show[:, 1:]).sum(2)[d.groups[subset]].mean(0)
        x["lost"] = dropped
        for k, b in enumerate((*caps, 0)):
            out = {key: (r[k] if b else r.mean()) for key, r in x.items()}
            yield dict(
                book=d.j,
                subset=subset,
                mode=mode,
                method=name,
                cap=b,
                n=int(d.groups[subset].sum()),
                **out,
                reward=out["complete"] + 0.5 * out["fraction"],
                tokens=d.fee[mask].sum(),
                reads=mask.sum(),
            )


def options(setting):
    for k in ("minimum", "greedy", "width", "priority", "upper", "lower", "unit", "all"):
        yield k, k, 0, setting
    for b in (1, 2, 4, 8):
        yield "batch" + str(b), "minimum", b, setting


def quantile(offer, prob, center, p):
    order = np.argsort(offer, axis=2, kind="stable")
    f = np.cumsum(np.take_along_axis(prob, order, axis=2), axis=2)
    k = (f < p).sum(2)
    out = center.copy()
    idx = np.take_along_axis(order, k[:, :, None], axis=2)
    out[:, : offer.shape[1]] = np.take_along_axis(offer, idx, axis=2)[:, :, 0]
    return out


def variants(offer, reader, x):
    yield from options(x)
    for prob in (0.1, 0.5, 0.9):
        yield (
            "quantile" + str(round(100 * prob)),
            "minimum",
            0,
            quantile(offer, reader.probability, x, prob),
        )


def verify(d, lo, hi, prices, oracle, live, caps, nested, smallest):
    """Even randomizing every unbought address in its full box cannot move a display."""
    assert not oracle.open.any()
    assert np.array_equal(live.show, oracle.show)
    width = d.fee.shape[1]
    a, b = lo.copy(), hi.copy()
    i, j = np.nonzero(live.paid)
    a[i, j] = b[i, j] = prices[i, j]
    check = certificate(d.words, d.fee, a, b, prices, caps, nested, False)
    assert not check.paid.any() and np.array_equal(check.show, live.show)
    assert np.all((d.fee * live.paid).sum(1) >= oracle.tokens)
    assert np.all(live.paid.sum(1) >= smallest.tokens)
    assert np.all(live.rounds <= width)


def assess(d, mode, rule, whole, quality_rows, work, samples, proofs):
    caps, nested = CASES[mode]
    main = rule["primary"]
    sweep = [reading(main["model"], k, main["temperature"]) for k in RADII]
    seen = set()
    for spec in (*rule.values(), *sweep):
        name = spec["method"]
        if name in seen:
            continue
        seen.add(name)
        primary = name == main["method"]
        reader = Book.from_table(d.data, spec["model"])
        offer, x, lo, hi = reader.priorities(d.words, spec["radius"], spec["temperature"])
        # Evaluate the online reader before calling any auditor.
        trials = variants(offer, reader, x) if primary else [("minimum", "minimum", 0, x)]
        results = []
        for label, method, limit, guess in trials:
            t = time.perf_counter()
            got = d.simulate(offer, guess, lo, hi, mode, caps, nested, method, limit)
            elapsed = time.perf_counter() - t
            results.append((label, got, elapsed))
        start = time.perf_counter()
        oracle = d.audit(offer, x, lo, hi, caps, nested)
        duration = time.perf_counter() - start
        unit = d.audit(offer, x, lo, hi, caps, nested, np.ones_like(d.fee))
        final = revealed(offer, x, d._bins)
        if primary:
            for info in independent(d, offer, x, lo, hi, caps, nested, oracle):
                samples.append(dict(mode=mode, **info))
        for label, got, elapsed in results:
            verify(d, lo, hi, final, oracle, got, caps, nested, unit)
            token = (got.paid * d.fee).sum(1)
            reads = got.paid.sum(1)
            if label == "minimum":
                quality_rows.extend(quality(d, got.show, got.paid, mode, name))
            if primary:
                for i in range(d.n):
                    proofs.append(
                        dict(
                            mode=mode,
                            policy=label,
                            book=d.j,
                            q=i,
                            tokens=token[i],
                            reads=reads[i],
                            rounds=got.rounds[i],
                            full=d.fee[i].sum(),
                            best=oracle.tokens[i],
                            fewest=unit.tokens[i],
                            must=oracle.mandatory[i].sum(),
                            paid_mask=int(
                                np.packbits(got.paid[i], bitorder="little").dot(256 ** np.arange(4))
                            ),
                            proof_mask=int(
                                np.packbits(oracle.paid[i], bitorder="little").dot(
                                    256 ** np.arange(4)
                                )
                            ),
                        )
                    )
            work.append(
                dict(
                    book=d.j,
                    mode=mode,
                    method=name,
                    policy=label,
                    primary=int(primary),
                    n=d.n,
                    reads=reads.sum(),
                    full_reads=got.paid.size,
                    tokens=token.sum(),
                    full=d.fee.sum(),
                    skips=(reads == 0).sum(),
                    matched=(token == oracle.tokens).sum(),
                    minimum=oracle.tokens.sum(),
                    minimum_reads=unit.tokens.sum(),
                    forced=oracle.mandatory.sum(),
                    forced_tokens=d.fee[oracle.mandatory].sum(),
                    unresolved=oracle.open.sum(),
                    nodes=oracle.nodes.sum(),
                    largest=oracle.nodes.max(),
                    rounds=got.rounds.sum(),
                    waves=len(got.messages),
                    seconds=elapsed,
                    proof_time=duration,
                )
            )
    for label, priority, mask in whole:
        answer = certificate(d.words, d.fee, priority, priority, priority, caps, nested)
        quality_rows.extend(quality(d, answer.show, mask, mode, label))


def study(part):
    net = Sensor("full")
    tree = ensemble()
    cfg = json.loads(POLICY.read_text())
    rows_out, work, samples, proofs = [], [], [], []
    t = time.perf_counter()
    for j in [16] if part == "pilot" else titles(part):
        d = Chapter(j)
        whole = list(controls(d, net, tree))
        for mode in CASES:
            rule = cfg["nested" if mode == "independent" else mode]
            assess(d, mode, rule, whole, rows_out, work, samples, proofs)
        print(j, len(work), len(samples), round(time.perf_counter() - t, 2), flush=True)
    for name, v in (
        ("books", rows_out),
        ("work", work),
        ("independent", samples),
        ("proofs", proofs),
    ):
        write(f"admission_{part}_{name}", v)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["pilot", "val", "test"])
    study(p.parse_args().part)
