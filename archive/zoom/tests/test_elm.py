from dataclasses import replace

import numpy as np
import pytest

from src.elm import (
    BASES,
    INSTRUCTION,
    NUMERIC,
    RANK,
    REFERENCE,
    Branch,
    bill,
    board,
    choose,
    finalists,
    marks,
    qualify,
    reached,
    screen,
    select_positions,
)
from src.velocity_apply import QWEN


def template(pad=0):
    return (
        [14582, 25, 7, 9, 10]
        + [99] * pad
        + sum(([j, 13, 19, 34, 11] for j in range(32, 36)), [])
        + list(INSTRUCTION)
    )


@pytest.mark.parametrize("w", [12, 24])
def test_valid_choices(w):
    ids = template()
    assert marks(ids) == [0, 5, 10, 15, 20, 25, 49]
    for b in screen():
        assert Branch.parse(b.name) == b
        if b.width != w:
            continue
        x = choose(b, ids, np.ones(49) if b.rank in NUMERIC else None)
        assert len(x) == w and x == sorted(set(x)) and x[-1] == 48
        if b.rank == "structure":
            assert x[: w // 6] == list(range(5 - w // 6, 5))
        if b.rank == "influence":
            assert x[:-1] == list(range(w - 1))
    with pytest.raises(ValueError):
        marks(ids[1:])
    with pytest.raises(ValueError):
        marks(ids[:2] + [33, 13] + ids[2:])
    with pytest.raises(ValueError):
        marks(ids[:-1])
    with pytest.raises(ValueError):
        choose(screen()[0], ids, None)
    with pytest.raises(ValueError):
        choose(screen()[0], ids, np.full(49, np.nan))
    with pytest.raises(ValueError):
        choose(screen()[0], ids, np.full(49, -1.0))
    with pytest.raises(ValueError):
        Branch.parse("single_15_10_omit")


@pytest.mark.parametrize("rank", RANK)
def test_independent_question_rankings(rank):
    rng = np.random.default_rng(411)
    rule = Branch(rank, 12, 24, "freeze")
    ts = [template(), template(19)]
    a = len(ts[0])
    x = {d: rng.random((2, sum(map(len, ts)))) for d in rule.taps}
    result = select_positions(rule, ts, x)
    if rule.taps:
        sy = np.stack([x[d][int(rank == "influence"), :a] for d in rule.taps])
        if rank == "influence":
            values = sy.sum(0)
        else:
            values = sy.max(0)
        assert result[0] == choose(rule, ts[0], values)
    for v in x.values():
        v[:, a:] = 99999
    assert result[0] == select_positions(rule, ts, x)[0]


def test_account_head_mask_and_probes():
    b = Branch("influence", 12, 24, "omit")
    n = 175
    p = 1009
    lens = [88, 87]
    out = bill(b.name, p, lens, 3)
    assert out["blocks"] == n * 12 + 16 * 48
    assert out["pairs"] == 12 * n * (p + n) + 16 * 48 * (p + 48)
    count = 4 * 2 * 8 * 32 * 128
    assert out["probes"] == count * (2 * p + 3 * n)
    assert (
        out["macs"]
        == out["blocks"] * QWEN.dense + out["pairs"] * QWEN.pair + count * (2 * p + 3 * n) + 6
    )
    frozen = bill(replace(b, mode="freeze").name, p, lens, 3)
    assert frozen["macs"] - out["macs"] == 16 * (n - 48) * (QWEN.write + QWEN.pair * 48)
    assert bill(replace(b, rank="cross").name, p, lens)["probes"] == count * (p + n)
    assert bill(replace(b, rank="single").name, p, lens)["probes"] == count * (p + n) // 4
    for name in BASES:
        d = 36 if name == "tile" else int(name[-2:])
        assert reached(name) == d
        assert bill(name, p, lens)["macs"] == d * n * (QWEN.dense + QWEN.pair * (p + n))


def test_disjoint_selection_rules():
    ref = dict(method=REFERENCE, n=200, difficult=100, correct=150, hard=80, blocks=500, macs=500)
    rows = [ref]
    for b in screen():
        v = b.start * 1000 + b.width
        rows.append(
            dict(
                ref,
                method=b.name,
                blocks=v,
                macs=v,
                correct=151 if b.start == 24 else 148,
                hard=78 if b.start <= 12 else 79,
            )
        )
    assert qualify(rows[1], ref) > 0 and qualify(rows[-1], ref) == 0
    assert qualify(dict(ref, correct=148, hard=79), ref) == 0
    one = finalists(rows[::-1], True)
    assert one == [f"{r}_{d}_12_omit" for r in RANK for d in (15, 24)]
    two = finalists([r for r in rows if r["method"] in [*one, REFERENCE]], False)
    assert two == one[::2]
    all_names, same = board(two)
    assert all_names == [*BASES, *two] and same == two
    with pytest.raises(ValueError):
        finalists(rows + [rows[-1]], True)
    with pytest.raises(ValueError):
        board(two[::-1])
