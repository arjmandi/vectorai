from types import SimpleNamespace

import numpy as np
from test_chervil import request

from src.chervil import FAMILIES, LONG, SHORT, assemble
from src.chervil_store import Entry, SourceRows, capture


def test_round_trip():
    p = request()
    v = assemble(p)
    table = {}

    class Machine:
        def __init__(self, n):
            self.n = n

        def num_feature(self):
            return self.n

        def predict(self, x, num_threads):
            return np.arange(len(x)) / len(x)

    for i, group in enumerate([LONG, SHORT]):
        for key in group:
            for j, name in enumerate(FAMILIES):
                n = (v.tokens if i else v.longs).shape[1] if j else v.ends[i]
                table[name, key] = Machine(n)
    block = [(SimpleNamespace(j=0, chosen=[]), None), (SourceRows.from_page(p), v)]
    d = capture(table, block)
    assert d["parents"].tolist() == [0, 0, 2]
    s = dict(**p.s, tokens=p.w, candidates=p.cs.tolist())
    e = Entry.load("demo", p.j, s, np.zeros(len(p.w)), d, 1)
    assert (
        e.unit[0] == v.guesses[0].part
        and e.pc[1, 0, 0] == 0.5
        and np.array_equal(e.prob, p.loc.astype("f"))
    )
