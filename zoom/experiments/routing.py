"""Explore the cost of protecting a subset of possible answers, using frozen rules."""

import sys

import numpy as np

from src.duet import resolve
from src.inspection_pairs import full

from .beam_policy import paired
from .common import write
from .duet_scores import PRICE, Panel
from .guard_eval import settings


def run(split):
    d = Panel(split)
    _, a, b = settings()
    assert a.directions == 1 and b.base == "beam1"
    off = ~d.limit
    needed = full(d.prior, d.width, d.obs, a) == 4
    needed &= d.eligible
    ans = resolve(d.prior, d.width, lambda i, j: d.small[i, j], lambda i, j, t: d.obs[i, j, t], b)
    opened = ans.big & d.eligible[:, None, None]
    little = ans.small & d.eligible[:, None]
    small_cost = (little * d.tiny).sum(1)
    delegate = (ans.selected == 4) & d.eligible
    local = d.combine(ans.selected, delegate, opened, base="beam1").ids
    other = d.compare(local)
    ref = d.compare(d.beam2)
    same = np.all(np.sort(d.ids, axis=2) == np.sort(d.beam2, axis=1)[:, None, :], axis=2)
    inside = (same & (np.arange(4)[None, :] < d.width[:, None])).any(1)
    outside = ~inside & d.eligible
    protected = off & needed & (ref == 2)
    hits = {}
    lines = []

    def assess(name, ask, used, also=None, seq=None):
        wide = ask & d.eligible
        take = outside & wide
        examined = used if seq is None else seq
        tokens_small = small_cost if also is None else small_cost * also
        # The first branch of the width-two trajectory contains all width-one probes.
        narrow = delegate & ~wide
        head = np.stack([d.ids[:, :, 0], d.ids[:, :, 1]], axis=2)
        reused = d.common & (
            wide[:, None, None] | (narrow[:, None, None] & (head == d.head[:, None, None]))
        )
        fresh = examined & ~reused
        base = wide * d.full_tokens + narrow * d.single_tokens
        total = (d.bytes * fresh).sum((1, 2)) + base
        inputs = fresh.sum((1, 2)) + wide * d.full_inputs + narrow * d.single_inputs
        tokens = total.mean()
        price = tokens + tokens_small.mean() * PRICE
        score = np.where(take, ref, other)
        hit = (score == 2).astype(int)
        delta = paired(hit - (ref == 2))
        hits[name] = hit
        lines.append(
            dict(
                method=name,
                n=len(hit),
                correct=hit.sum(),
                em=hit.mean(),
                calls=inputs.mean(),
                tokens=tokens,
                without_reuse=(base + (d.bytes * examined).sum((1, 2))).mean(),
                tiny=tokens_small.mean(),
                price=price,
                ratio=d.full_tokens.mean() / price,
                beam1=narrow.sum(),
                beam2=wide.sum(),
                intervened=take.sum(),
                tail=len(hit[off]),
                tail_hits=hit[off].sum(),
                protected=protected.sum(),
                protected_loss=(hit[protected] == 0).sum(),
                **delta,
            )
        )

    assess("B", np.zeros_like(needed), opened)
    assess("B_delegates", delegate, opened)
    # After B, use the direct scores already obtained as evidence of A acceptance.
    valid = np.arange(4)[None, :] < d.width[:, None]
    for extra in range(5):
        used = opened.copy()
        for turn in range(extra + 1):
            lo = d.prior + np.where(used[:, :, 0], a.adjust(d.obs[:, :, 0]), -a.cap)
            risk = (np.where(valid, lo, -np.inf).max(1) < a.outside) & d.eligible
            if turn == extra:
                break
            eligible = risk[:, None] & valid & ~used[:, :, 0] & (d.prior >= a.outside)
            rows = np.flatnonzero(eligible.any(1))
            ids = np.where(eligible[rows], d.prior[rows], -np.inf).argmax(1)
            used[rows, ids, 0] = True
        assert (risk[needed]).all()
        assess(f"proof_{extra}", risk, used)
        assert not lines[-1]["protected_loss"]
    assert np.array_equal(risk, needed)
    # Run A first. When full search already has a qualifying outside answer, skip B.
    seen = np.zeros_like(opened)
    for _ in range(4):
        lo = d.prior + np.where(seen[:, :, 0], a.adjust(d.obs[:, :, 0]), -a.cap)
        risk = (np.where(valid, lo, -np.inf).max(1) < a.outside) & d.eligible
        eligible = risk[:, None] & valid & ~seen[:, :, 0] & (d.prior >= a.outside)
        i = np.flatnonzero(eligible.any(1))
        item = np.where(eligible[i], d.prior[i], -np.inf).argmax(1)
        seen[i, item, 0] = True
    lo = d.prior + np.where(seen[:, :, 0], a.adjust(d.obs[:, :, 0]), -a.cap)
    earlier = (np.where(valid, lo, -np.inf).max(1) < a.outside) & d.eligible
    assert np.array_equal(earlier, needed)
    use = ~(earlier & outside)
    assess("A_first", earlier, seen | (opened & use[:, None, None]), also=use)
    assert np.array_equal(hits["A_first"], hits["proof_4"])
    assert not lines[-1]["protected_loss"]
    write("routing_" + split, lines)
    for a0 in lines:
        print(
            a0["method"],
            a0["correct"],
            a0["tail_hits"],
            round(a0["price"], 2),
            round(a0["ratio"], 2),
        )
    write(
        "routing_" + split + "_diff",
        [
            dict(method=k, baseline=m, **paired(x - y))
            for k, x in hits.items()
            for m, y in hits.items()
            if k != m
        ],
    )


if __name__ == "__main__":
    for split in sys.argv[1:]:
        run(split)
