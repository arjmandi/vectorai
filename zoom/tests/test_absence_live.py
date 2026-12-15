from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

import torch

from src.absence import Request
from src.absence_decision import Offer, propose
from src.absence_live import Batch, Plan, Reader, batches, reply
from src.absence_model import HALTS
from src.absence_policy import WAYS, Gate, depth, features, together
from src.fact_codec import Coordinates


def sample(m, seed=2):
    rng = np.random.default_rng(seed)
    q = []
    code = []
    for _ in range(m):
        n = int(rng.integers(5, 65))
        s = "b" * (n - 2)
        q.append(Request("Anna", s, "Where is Anna?"))
        ids = np.r_[100, rng.integers(1, 150, n - 2), 102]
        shape = np.r_[1, np.full(n - 2, 3), 2]
        loc = np.r_[0, np.arange(n - 2), 0]
        code.append(Coordinates(ids, shape, loc, loc, loc + 1))
    return q, code


class Toy:
    def __init__(self):
        self.stats = Counter()

    def start(self, ids, shape):
        self.stats["read4"] += len(ids)
        return torch.cos(ids.float() * 0.102).unsqueeze(-1)

    def middle(self, x, visible):
        self.stats["read8"] += len(x)
        assert x.shape[:2] == visible.shape
        return -x + 0.19

    def answer(self, name, x, visible):
        self.stats[name] += len(x)
        assert x.shape[:2] == visible.shape
        scale = -0.5 if name == "many" else 1.0
        return torch.cat([x * scale, x * 0.326], -1)


class Predict:
    def __init__(self, early):
        self.early = early

    def predict(self, x, thread_count):
        assert thread_count == 1
        g = np.sin(x[:, 18] + x[:, 2]) * 0.4 + 0.35
        if not self.early:
            return np.column_stack((g, 1 - g))
        return np.column_stack((g, 1 - g, g, np.ones((len(g), 15))))


def choices():
    return {
        label: SimpleNamespace(many=label != "ends", key="margin", cut=0.1)
        for label in (*HALTS, "frozen")
    }


@pytest.mark.parametrize("name", [*HALTS, "frozen"])
def test_direct_computes_only_the_final_head(name):
    q, rows = sample(10)
    r = Reader(Toy(), choices(), Plan(name))
    answers, levels = r.run(Batch.from_rows(rows), q, Counter())
    assert len(answers) == 10
    k = 1 if name.startswith("early") else 2 if name.startswith("mid") else 3
    assert (levels == k).all()
    expected = Counter(read4=10)
    expected["ends" if name == "frozen" else name] = 10
    if k > 1:
        expected["read8"] = 10
    assert r.model.stats == expected


@pytest.mark.parametrize("name", WAYS)
@pytest.mark.parametrize("price", [-2.0, 0.2, 0.7, 0.95, 4.0, 1e4])
@pytest.mark.parametrize("head", ["flow", "linear"])
def test_live_uses_only_admitted_hidden_states(name, price, head):
    q, rows = sample(41)
    table = Batch.from_rows(rows)
    gate = Gate(Predict(True), Predict(False), Predict(False))
    option = Plan(name, head, price)
    d = choices()
    reader = Reader(Toy(), d, option, gate)
    bill = Counter()
    ans, observed = reader.run(table, q, bill)

    toy = Toy()
    visible = table.shape != 0
    x = toy.start(table.ids, table.shape)
    middle = toy.middle(x, visible)
    controls = []
    point = []
    for rule in ("early_" + head, "mid_" + head, "many"):
        v = toy.answer(rule, x if rule.startswith("early") else middle, visible)
        offers = propose(v.numpy(), table.shape.numpy() >= 3, table.left, table.right)
        controls.append(offers)
        point.append(features(d[rule], offers, q, table.length))
    both = together(point[0], point[1], *controls[:2])
    cuts = gate.cutoffs(point[0], point[1], both, table.length)
    expected = depth(*cuts[name], price)
    assert np.array_equal(expected, observed)
    for i, stage in enumerate(expected):
        rule = ("early_" + head, "mid_" + head, "many")[stage - 1]
        assert ans[i] == reply(controls[stage - 1][i], q[i].sentence, d[rule])
    actual = reader.model.stats
    assert actual["read4"] == len(q)
    assert actual["read8"] == sum(expected > 1)
    assert actual["many"] == sum(expected == 3)
    assert actual["early_" + head] == (len(q) if name != "middle" else 0)
    assert actual["mid_" + head] == (sum(expected > 1) if name != "direct" else 0)
    assert bill["tokens"] == expected @ table.length
    assert bill["visits"] == expected.sum()
    assert bill["padded"] >= bill["tokens"]


@pytest.mark.parametrize("n", [1, 7, 64, 830])
def test_grouping(n):
    _, rows = sample(n)
    partitions = list(batches(rows, 60, 16))
    assert sorted(i for part in partitions for i in part) == list(range(n))
    for ids in partitions:
        assert 1 <= len(ids) <= 16
        assert len(ids) == 1 or len(ids) * max(len(rows[i].ids) for i in ids) <= 60


def test_reject_invalid_addresses():
    c = choices()["many"]
    for span in ((-1, 1), (1, 1), (0, 5)):
        with pytest.raises(ValueError):
            reply(Offer(span, (), (0.2,)), "xyz", c)
    with pytest.raises(ValueError):
        reply(Offer((0, 2), ((0, 2), (1, 3)), (0.2,)), "xyz", c)
    assert reply(Offer((0, 2), (), (c.cut,)), "xyz", c) == ("", ())


def test_single_request():
    q, rows = sample(1)
    net = Toy()
    responses, levels = Reader(
        net, choices(), Plan("direct", price=0.0), Gate(Predict(1), None, None)
    ).run(Batch.from_rows(rows), q, Counter())
    assert len(responses) == 1
    assert int(levels[0]) in (1, 3)


@pytest.mark.parametrize(
    "name", ["reserve", "positive", "direct", "myopic", "share", "confidence", "risk", "stop"]
)
@pytest.mark.parametrize("n", [1, 63, 512])
@pytest.mark.parametrize("budget", [500, 750])
def test_capped_predictions_are_live(monkeypatch, name, n, budget):
    from src.absence_batch import Capped
    from src.absence_cap import Allocation

    q, rows = sample(n, 3879)
    lookup = iter(rows)
    monkeypatch.setattr("src.absence_batch.encode", lambda *_: next(lookup))
    table = Batch.from_rows(rows)
    gate = Gate(Predict(True), Predict(False), Predict(False))
    option = Allocation(name, budget, ratio=0.73, price=0.09)
    d = choices()
    reader = Capped(Toy(), d, gate, "flow", option, capacity=1024)
    output, counts, bill = reader(q)
    assert bill["tokens"] * 1000 <= budget * bill["available"]

    toy = Toy()
    visible = table.shape != 0
    x = toy.start(table.ids, table.shape)
    middle = toy.middle(x, visible)
    labels = ("early_flow", "mid_flow", "many")
    controls = []
    point = []
    for rule in labels:
        v = toy.answer(rule, x if rule.startswith("early") else middle, visible)
        offers = propose(v.numpy(), table.shape.numpy() >= 3, table.left, table.right)
        controls.append(offers)
        point.append(features(d[rule], offers, q, table.length))
    both = together(point[0], point[1], *controls[:2])
    expected = option.simulate(
        gate.prediction(gate.first, point[0]),
        gate.prediction(gate.second, both),
        point[0][:, 0],
        point[1][:, 0],
        table.length,
    )
    assert np.array_equal(expected, counts)
    for i, stage in enumerate(expected):
        assert output[i] == reply(controls[stage - 1][i], q[i].sentence, d[labels[stage - 1]])
    assert reader.model.stats["read4"] == n
    assert reader.model.stats["read8"] == int(sum(expected > 1))
    assert reader.model.stats["many"] == int(sum(expected == 3))
    assert reader.model.stats["mid_flow"] == (0 if name == "direct" else int(sum(expected > 1)))
