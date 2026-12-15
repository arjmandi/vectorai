import io
import json
from itertools import permutations, product

import numpy as np
import pytest

from src.native import extension
from src.two_edges import Path, decide, proposal, transition_rows
from src.two_memory import Vocabulary
from src.two_refine import OBSERVED, refine
from src.two_roles import ROLES, assign, source_key
from src.two_sentences import conditional, metric, replies
from src.two_titles import Network
from src.twowiki import Problem, separated, stream


@pytest.mark.parametrize("block", [1, 2, 4, 8, 63, 512])
def test_reading_json(block):
    rows = [{"a": "x, \t \n🌊", "n": [[True, 1, None]]}, {"y": "z"}] * 2
    for escape in (False, True):
        s = json.dumps(rows, ensure_ascii=escape)
        assert list(stream(io.StringIO(s), block)) == rows
        for bad in [s[:-1], s[1:], s + s, "[{},]", "[{},1]", "[{}{}]", ""]:
            with pytest.raises(ValueError):
                list(stream(io.StringIO(bad), block))


@pytest.mark.parametrize("seed", range(150))
def test_distinct_pairs(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(3, 10)
    r = 2 if n > 3 and seed % 3 else 1
    ids = tuple(map(int, rng.permutation(n)))
    roots = ids[:r]
    rest = ids[r:]
    path = Path(roots, rest, "director")
    raw = rng.normal(size=(r, n - r)) * 1.5
    parent = rng.normal(size=n)
    weight = rng.random()
    scores = raw * weight + (1 - weight) * parent[list(rest)]
    # Independent first events of r exponential races. Condition on different targets.
    p = np.exp(scores)
    p /= p.sum(1, keepdims=True)
    masses = {}
    counts = dict.fromkeys(rest, 0.0)
    for draw in product(range(len(rest)), repeat=r):
        vertex = tuple(rest[i] for i in draw)
        chance = np.prod([p[h, i] for h, i in enumerate(draw)])
        for k in vertex:
            counts[k] += chance
        atoms = frozenset(vertex)
        if len(atoms) == r:
            masses[atoms] = masses.get(atoms, 0.0) + chance
    match = max(masses, key=masses.get)
    frequency = {k: sum(z for a, z in masses.items() if k in a) for k in rest}
    expect = dict(
        matching=match,
        marginal=sorted(rest, key=frequency.get, reverse=True)[:r],
        separate=sorted(rest, key=counts.get, reverse=True)[:r],
    )
    for mode, targets in expect.items():
        obtained = decide(path, raw.ravel(), parent, weight, mode)
        assert obtained[:r] == roots
        assert set(obtained[r:]) == set(targets)
        assert set(decide(path, raw + 9000.0, parent, weight, mode)) == set(obtained)


def row():
    return dict(
        question="Where was the director of film The Falcon born?",
        context=[
            ("The Falcon", ["A film directed by Ava Smith.", "It was her second film."]),
            ("Ava Smith", ["Ava worked in film.", "She was born in Berlin."]),
            ("Another", ["Ava is mentioned here."]),
            ("Another", ["Ava is mentioned here.", "Second sentence."]),
        ],
        supporting_facts=[["The Falcon", 0], ["Ava Smith", 1]],
        type="one",
        answer="Berlin",
    )


def test_separated_and_permuted():
    src = row()
    original, labels = separated(src)
    net = Network(original)
    assert len(net.names) == 3
    assert len(net.sentences[net.names.index("Another")]) == 2
    assert labels == {("The Falcon", 0), ("Ava Smith", 1)}
    for permuted in permutations(src["context"]):
        changed = dict(src, context=permuted, answer="ZZZ", type="other", supporting_facts=[])
        q, truth = separated(changed)
        assert q == original and len(truth) == 0
        v = Network(q)
        assert np.array_equal(v.features(), net.features())
        assert np.array_equal(v.count_features(), net.count_features())
    scores = np.array([3.0 if t == "The Falcon" else 0.0 for t in net.names])
    path = proposal(net, scores, 2)
    assert path is not None and path.role == "director"
    assert np.isfinite(path.features(net)).all()
    assert proposal(net, scores, 2, -1) is None
    with pytest.raises(ValueError):
        transition_rows(net, 0, "director", (0,))


def test_memory_and_shapes():
    net = Network(separated(row())[0])
    vocab = Vocabulary.empty()
    chosen = [net.names.index(t) for t in ("The Falcon", "Ava Smith")]
    roles = assign(net.row.question, ["The Falcon", "Ava Smith"])
    assert [ROLES[i] for i in roles] == ["director", "born_place"]
    f, addresses = conditional(net, chosen)
    odds = np.arange(len(addresses))
    empty = refine(net, chosen, f, odds, vocab)
    assert not empty[:, -OBSERVED:].any()
    i = chosen[1]
    sentences = net.sentences[i]
    vocab.update("Ava Smith", sentences, roles[1], [1])
    v = vocab.features("Ava Smith", sentences, roles[1])
    np.testing.assert_array_equal(v[:, 0], [1, 1])
    np.testing.assert_array_equal(v[:, 1], [0, 1])
    assert not vocab.features("Ava Smith", sentences, roles[0])[:, :8].any()
    assert not vocab.features("Ava Smith", sentences[::-1], roles[1]).any()
    coords = refine(net, chosen, f, odds, vocab)
    independent = refine(net, chosen, f, odds, vocab, False)
    np.testing.assert_array_equal(independent, coords[:, :-OBSERVED])
    assert np.isfinite(coords).all() and (coords[:, -OBSERVED] > 0).sum() == 2
    x = vocab.terms(sentences, roles[1])
    assert x.shape == (2, 50)
    assert x[1, 4] > 0 and x[0, 6] < 0
    assert source_key("a", ("bc",)) != source_key("ab", ("c",))


def test_word_counts():
    lib = extension("two_vocabulary")
    table = lib.empty(2)
    lib.add(table, ["Film Film", "film", " ", "film"], [0, 0, 1, 1], [1, 1, 1, 0])
    np.testing.assert_array_equal(table[:, 0, :], [[0, 2], [1, 1]])
    assert table[0, 1:65537, 1].sum() == 2
    assert (lib.score(table, ["film"], [0])[0, :2] == 1).all()
    assert not lib.score(table, [" "], [1]).any()
    for r, labels in [([1], []), ([-1], [1]), ([1], [2])]:
        with pytest.raises(ValueError):
            lib.add(table, ["film"], r, labels)
    with pytest.raises(ValueError):
        lib.score(np.ones((1, 1, 1), "u4"), ["film"], [0])


@pytest.mark.parametrize("seed", range(200))
def test_legal_map(seed):
    rng = np.random.default_rng(seed)
    names = [str(i) for i in range(2)]
    addresses = [(t, j) for t in names for j in range(3)]
    logits = rng.normal(size=len(addresses))
    threshold = rng.normal()
    got = replies(addresses, logits, threshold)

    def gain(selected):
        return sum(logits[i] - threshold for i, t in enumerate(addresses) if t in selected)

    for mask in product([0, 1], repeat=6):
        active = {a for a, use in zip(addresses, mask, strict=True) if use}
        if len({t for t, _ in active}) == 2:
            assert gain(got) >= gain(active) - 1e-10
    true = {a for a in addresses if rng.random() < 0.4}
    exact, f1, pr, rec = metric(got, true)
    assert exact == int(got == true)
    assert f1 == 2 * len(got & true) / (len(got) + len(true))
    assert pr == len(got & true) / len(got)
    assert rec == len(got & true) / max(1, len(true))


def test_reference_deduplication():
    assert metric([("X", 0), ("X", 0)], [("x", 0)]) == (1, 1.0, 1.0, 1.0)
    assert metric([("X", 0), ("x", 0), ("Y", 1)], [("x", 0)]) == (0, 0.8, 2 / 3, 1.0)
    one = Problem("q", ("s",), (("a",),))
    with pytest.raises(ValueError):
        Network(one)
    with pytest.raises(ValueError):
        replies([("x", 1)], [])
    with pytest.raises(ValueError):
        decide(Path((1,), (1, 2), "director"), [0, 0], np.zeros(3))
