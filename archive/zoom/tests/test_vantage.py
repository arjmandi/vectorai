from dataclasses import replace

import numpy as np
import pytest

from src.council import FITS, STEPS, TARGETS, WIDTH, K, proposals
from src.vantage_data import Article, group, table, write
from src.vantage_vote import EARLY, Election, step
from src.velocity_fit import DEPTHS, PLANS, Gate
from src.velocity_law import Probe


def voter(cut=0.3):
    rng = np.random.default_rng(358522)
    params = {"scale": rng.uniform(0.1, 2, size=(STEPS, K))}
    for a in FITS:
        for b in TARGETS:
            params[a + "_" + b] = rng.normal(size=(STEPS, WIDTH * (2 if a == "path" else 1))) / 6
    gates = {}
    for key, (kind, shift) in PLANS.items():
        gates[key] = []
        method = "pair" if kind == "change" else kind
        for d in DEPTHS:
            probe = None
            if key != "raw":
                w = tuple(
                    rng.normal(size=((4 * d if method == "logits" else 64), 4)) * 0.03
                    for _ in range(2 if method == "pair" else 1)
                )
                probe = Probe(method, shift, w, rng.normal(size=4) * 0.1)
            gates[key].append(Gate(key, d, 0.1, 0.8, probe))
    rules = {k: {"teacher": {"start": 0 if i < 2 else 4, "cut": cut}} for i, k in enumerate(EARLY)}
    return Election(gates, params, rules)


@pytest.mark.parametrize("seed", range(6))
def test_next_vote_matches_batch(seed):
    m = voter()
    z = np.random.default_rng(seed).standard_normal((11, STEPS, K, 4))
    z[1, 2, :, :] = 0
    z[0, ::2, :, 3] = 100
    fixed = {v.name: v for v in proposals(z, m.params, m.gates)}
    for k in ("local_human", *EARLY[:3]):
        last = acc = None
        for j in range(STEPS):
            answer, gap, last, acc = step(z[:, j], m.params, k, j, last, acc)
            assert np.array_equal(answer, fixed[k].answer[:, j])
            assert np.allclose(gap, fixed[k].confidence[:, j], atol=1e-10)
    with pytest.raises(ValueError):
        step(z[:, 3], m.params, "path_teacher", 3)
    with pytest.raises(ValueError):
        replace(m, rules={**m.rules, "path_teacher": {"teacher": {"cut": 2, "start": 5}}})


def record(i):
    q = dict(question_unique_id=str(i), question="What?", options=list("abcd"))
    return dict(article_id=0, source="misc", article="Article", set_unique_id=i, questions=[q])


def test_author_sets():
    x, y = record(0), record(1)
    assert len(group([x, y])[0][2]) == 2
    assert group([y, x]) == group([x, y, {"source": "Gutenberg"}])
    for records in [
        [x],
        [x, x],
        [x, y, record(3)],
        [x, {**y, "article": "B"}],
        [x, {**y, "questions": x["questions"]}],
    ]:
        with pytest.raises(ValueError):
            group(records)
    assert Article("dev", 2, "", "", "").seed == 271903
    with pytest.raises(ValueError):
        _ = Article("train", 2, "", "", "").seed


def test_public_records(tmp_path):
    out = [{"a": "a,b", "b": "ok"}]
    write("x", out, folder=tmp_path)
    assert table("x", tmp_path) == out
    write("x", out, True, tmp_path)
    with pytest.raises(ValueError):
        write("x", [{"a": 1}], folder=tmp_path)


@pytest.mark.parametrize("n", [1, 8, 9, 16, 19, 23, 24, 25])
def test_one_complete_article(n, tmp_path):
    import copy

    from src.vantage_log import decode, positions, read, restore_order, save
    from src.vantage_vote import FIXED, READERS

    ref = Article("dev", 13, "", "", "")
    writers, orders = restore_order(ref.seed, n)
    rng = np.random.default_rng(ref.seed)
    lengths = rng.integers(10, 40, n).tolist()
    answers = {k: (rng.integers(0, 4, n), np.full(n, 28 if k in FIXED else 36)) for k in READERS}
    calls = []
    for q, a, b, slot, k in orders:
        calls.append(
            dict(
                queued=q,
                start=a,
                end=b,
                slot=slot,
                reader=k,
                answer=answers[k][0][a:b].tolist(),
                stage=answers[k][1][a:b].tolist(),
                seconds=3,
                tokens=sum(lengths[a:b]),
            )
        )
    x = dict(
        calls=calls,
        build=[dict(layers=d, seconds=1.1, bytes=100) for d in writers],
        common=2,
        native=0.01,
    )
    y = decode(x, ref, lengths, answers)
    for (_, k), r in y.items():
        assert np.array_equal(r, answers[k])
    for key in ("answer", "stage", "tokens", "reader", "queued", "slot"):
        other = copy.deepcopy(x)
        row = other["calls"][0]
        if key in ("answer", "stage"):
            row[key][0] = (row[key][0] + 1) % 4
        else:
            row[key] = None
        with pytest.raises(ValueError):
            decode(other, ref, lengths, answers)
    save(ref, x, {"test": np.arange(n)}, tmp_path)
    log, data, record = read(ref, tmp_path)
    assert log == x and record["article"] == ref.number and len(data["test"]) == n
    with pytest.raises(ValueError):
        save(ref, x, {}, tmp_path)
    positions(ref, tmp_path)[1].write_bytes(b"bad")
    with pytest.raises(ValueError):
        read(ref, tmp_path)
