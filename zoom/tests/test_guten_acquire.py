import numpy as np
import pytest

from src.guten_acquire import EXACT, MENU, NAMES, K, Quote, Reader, audit, calls, measure, whole


def bank(seed=5):
    rng = np.random.default_rng(seed)
    n = 4096
    cols = np.tile(np.arange(K) * 128, (2, 1))
    a = cols + 15
    b = cols + 70
    fields = dict(left=a, right=b, reader_work=rng.integers(1, 99, (2, K, 2)))
    for kg in ("read", "initial"):
        fields[kg + "_rank"] = rng.normal(-3, 1, a.shape)
        fields[kg + "_middle"] = rng.normal(-2, 3, a.shape)
    for kg in ("syntax", "reply"):
        t = cols[:, :, None] + rng.integers(12, 48, (2, K, 13))
        fields["shape_" + kg + "_extent"] = np.stack((t, t + rng.integers(9, 43, t.shape)), axis=-1)
        fields["shape_" + kg + "_mass"] = rng.dirichlet(np.ones(13), size=a.shape)
    return fields, n


def group(z, n, k):
    a = [measure(z, i, n, k)[0] for i in range(len(z["left"]))]
    return {col: np.stack([b[col] for b in a]) for col in a[0]}


@pytest.mark.parametrize("chosen", [None, *NAMES])
def test_paths(chosen):
    z, n = bank()
    v = group(z, n, chosen)
    audit(v, n, chosen)
    m = EXACT if chosen is None else MENU
    assert v["gain"].shape == (2, len(m), 3)
    v["charge"][0, 0, 0] += 1
    with pytest.raises(ValueError):
        audit(v, n, chosen)


def test_ignore_every_unpaid_response():
    z, n = bank()
    q = Quote.from_bank(z, 0, n)
    for name in NAMES[:-1]:
        p = q.problem(name)
        for permit in (False, True):
            pred = calls(p, Reader(z, 0), permit)
            masked = {k: v.copy() for k, v in z.items()}
            unknown = sorted(set(range(K)) - set(pred.order))
            for k, v in masked.items():
                if k.startswith(("shape_reply", "read_")):
                    v[0, unknown] = np.nan if v.dtype.kind == "f" else -10000
            again = calls(p, Reader(masked, 0), permit)
            assert pred.order == again.order and pred.answer.same(again.answer)
            assert pred.answer.same(whole(p, Reader(z, 0))[1])
    assert len(calls(q.problem(NAMES[0]), Reader(z, 0)).order) < K


def test_transfer_costs_and_refusal_to_repeat():
    z, n = bank()
    q = Quote.from_bank(z, 0, n)
    reader = Reader(z, 0)
    p = q.problem("cap2")
    path = calls(p, reader)
    assert np.array_equal(
        path.price(z["reader_work"][0]), z["reader_work"][0, list(path.order)].sum(0)
    )
    with pytest.raises(ValueError):
        reader.request(path.order[0], 100)
