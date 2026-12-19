import numpy as np

from experiments.glint_record import filtered, record, unpack
from src.glimpse import prepare
from src.glimpse_read import STAGES, Batch, reader


def test_removing_terms():
    b = prepare(
        ["rain snow frost", "rain snow water", "rain glass pond", "rain stream"],
        lambda d: np.full((len(d.keys), 2), [0.25, 0.04]),
    )
    qs = ["rain rain frost", "rain " * 57 + "snow pond", "rain " * 250, "x", "snow rain stream"]
    x = Batch.from_text(b.index, qs)
    y = Batch.from_text(b.index, [q.replace("rain", "x") for q in qs])
    a, stops = filtered(b, x, "p50")
    np.testing.assert_array_equal(a, y.items)
    assert stops[1, 0] == stops[0, 4]
    f, other = reader(b).batch(*filtered(b, x, "all"))
    g, ini = reader(b).batch(*x.inputs())
    np.testing.assert_array_equal(f, g)
    np.testing.assert_array_equal(other, ini)
    rng = np.random.default_rng(42)
    model = {m: rng.normal(size=(5, 2, width - s)) for m, (s, width) in STAGES.items()}
    tab = record(b, "2", qs[:3] + qs[4:], np.arange(4), model, {m: m for m in model})
    p = unpack(tab)
    assert p.q == 4 and len(p.by) == 30
    assert (p.by["order_p50"]["postings"][2] == 0).all()
