import numpy as np

from src.linden import CHANNELS, RULES, Store, recipients
from src.linden_bill import charges
from src.linden_cost import debit, transfers
from src.pine import Layout
from src.rowan import Input


def test_count_actual_nonempty_sides():
    rng = np.random.default_rng(1284)
    for i in range(12):
        n = 5 + i
        tokens = list(range(100, 100 + n))
        pack = Input.make([([21, 22], tokens), ([23], tokens[:3])])
        z = rng.integers(0, 3, size=(2, n))
        z[1, 3:] = 0
        z[0, i] = 2
        z[1, i % 3] = 2
        path = Layout.make(pack, z.astype("i"))
        flow = transfers(pack, path)
        q = charges(pack, path)
        base = {k: int(v.sum()) for k, v in q.items()}
        memory = Store(np.ones((n + 3, CHANNELS), "f"), np.array([0, n, n + 3], dtype="i"))
        for k in RULES:
            tensors = memory.messages(np.arange(2), pack, path, k)
            row = debit(k, base, base, flow)
            assert row["input_array_bytes"] == sum(p.nbytes for p in tensors)
            assert row["nonempty_means"] == sum(np.count_nonzero(p[:, :, -2:]) for p in tensors)
            assert row["own"] == sum(np.sum(a >= 0) for a in recipients(pack, path))
            assert row["gap_accumulations"] == (
                row["omitted"] + (row["interior"] if k != "nearest" else 0)
            ) * CHANNELS * (k != "self")
        for k in ("none", "previous"):
            row = debit(k, base, base, flow)
            assert row["charged_mac"] == base["mac"]
            assert row["code_values_read"] == row["input_array_bytes"] == 0
