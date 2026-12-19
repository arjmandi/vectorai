import numpy as np
import pytest
from scipy.special import expit

from src.clause_data import pack_row
from src.clause_exit import (
    NAMES,
    RULES,
    buy,
    choose,
    describe,
    fill,
    fraction,
    order,
    priority,
    staged,
    static,
)


def sample(seed):
    g = np.random.default_rng(seed)
    n = 29
    ids = [[int(j) for j in g.integers(10, 600, size=int(g.integers(0, 12)))] for _ in range(n)]
    groups = [pack_row(ids, slice(0, 10), cap=12), pack_row(ids, slice(10, n), cap=19)]
    return groups, g.normal(size=(n, 17, 4)), g.normal(size=(n, 17, 4))


@pytest.mark.parametrize("policy", NAMES)
def test_reveals_only_selected(policy):
    groups, h, z = sample(618)
    chosen = buy(groups, h, policy)
    counts = describe(groups, chosen)
    assert counts["late_windows"] == sum((len(d) * fraction(policy) + 7) // 8 for d in groups)
    assert counts["work"] == pytest.approx(
        0.5 + 0.5 * sum(map(len, chosen)) / sum(len(p) for d in groups for p in d)
    )
    rows = [s for p in chosen for s in p.spans]
    assert rows == sorted(set(rows))
    use = np.full_like(z, np.nan)
    use[rows] = z[rows]
    result = fill(chosen, h, use)
    assert np.array_equal(result, fill(chosen, h, z))
    assert np.array_equal(result[0], h)
    assert np.array_equal(result[1, rows], z[rows])
    other = np.setdiff1d(np.arange(len(z)), rows)
    assert np.array_equal(result[1, other], h[other])
    if static(policy):
        assert buy(groups, np.full_like(h, np.nan), policy) == chosen
    else:
        with pytest.raises(ValueError):
            buy(groups, np.full_like(h, np.nan), policy)
    for d in groups:
        j = order(d, h, policy)
        assert sorted(j) == list(range(len(d)))
        if policy in ("full", "early"):
            continue
        method, cost, _ = policy.split("_")
        v = priority(d, h, method) / np.array(list(map(len, d))) ** int(cost)
        assert list(j) == sorted(range(len(d)), key=lambda i: (-v[i], i))


@pytest.mark.parametrize("seed", range(19))
def test_priority(seed):
    groups, h, z = sample(seed)
    for d in groups:
        for key in RULES[2:]:
            scores = priority(d, h, key)
            for s, p in zip(scores, d, strict=True):
                x = h[p.spans]
                a = x[..., 0]
                pr = expit(a - np.log(6.0))
                r = expit(x[..., 1])
                doc = expit(h[[i for w in d for i in w.spans], :, 0] - np.log(6.0))
                val = {
                    "hazard": -np.log(1 - pr).sum(),
                    "relative": (pr.max(0) / doc.max(0)).sum(),
                    "boundary": expit(-np.abs(a).min()),
                    "peak": expit(a.max()),
                    "variance": np.sum(pr * (1 - pr)),
                    "sign": np.sum(pr * r * (1 - r)),
                }[key]
                assert s == pytest.approx(val)


def test_select():
    def row(name, tok, score, k=0.5):
        return dict(
            policy=name, layer_tokens=tok, mean=score, map=0.8, p80=0.7, acc=0.6, e=0.9, c=k
        )

    s = choose(
        [
            row("early", 0, 0.64, 0.48),
            row("full", 10, 0.7),
            row("peak_1_4", 8, 0.70),
            row("sign_0_4", 9, 0.72),
            row("original_0_1", 5, 0.69),
        ]
    )
    assert s == dict(selected="original_0_1", half="sign_0_4")
    with pytest.raises(ValueError):
        fraction("peak_0_9")


@pytest.mark.parametrize("name", ["full", "early", "variance_1_4", "relative_0_1"])
def test_staging(name):
    torch = pytest.importorskip("torch")
    nn = torch.nn
    groups, h, z = sample(343)
    counts = [0] * 12

    class Embedding(nn.Module):
        def forward(self, input_ids):
            return input_ids.float()[..., None]

    class Layer(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.index = index

        def forward(self, u, attention_mask=None):
            counts[self.index] += len(u)
            return (u + 1,)

    class Head(nn.Module):
        def forward(self, u, last, tok, count):
            return u.flatten()[last, None, None].expand(len(count), 17, 4)

    net = nn.Module()
    net.net = nn.Module()
    net.net.embeddings = Embedding()
    net.net.encoder = nn.Module()
    net.net.encoder.layer = nn.ModuleList(Layer(j) for j in range(12))
    net.net.config = type("Config", (), {"hidden_size": 1})
    net.first = net.second = Head()
    out, paid, cost = staged(net.eval(), groups, len(h), name, maximum=45, block=1)
    assert counts == [cost["windows"]] * 6 + [len(paid)] * 6
    assert np.array_equal(out, fill(paid, np.full_like(h, 108), np.full_like(z, 114)))
    assert cost["padded"] >= cost["layer_tokens"]
    with pytest.raises(ValueError):
        staged(net, groups, len(h) + 1, name)
