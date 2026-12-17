"""A small public numerical test. No raw books, requests, gold marks or answer scores."""

import numpy as np

from src.data import OUT
from src.guten import check
from src.guten_bank import restrict
from src.guten_display import forecasts
from src.guten_windows import solve
from src.velocity_store import check_seals

from .guten_data import catalog
from .guten_forecast import load
from .guten_show import access, read
from .reader_replay import records


def collect():
    check_seals("BIND-CORE", "BIND-DISPLAY", "GUTEN-TEST-FORECASTS")
    name = access("test")
    check(name == "plan_mix_wide")
    original = read("test")
    ledger = records("guten_test_forecasts")
    cells = []
    counts = []
    order = []
    for m, c in zip(catalog("test"), ledger, strict=True):
        z, info = load(m)
        check({k: str(v) for k, v in info["book"].items()} == c)
        y = original[m["book"]]
        index = y.methods.index(name)
        n = int(m["words"])
        count = 0
        for i, (s, w) in enumerate(forecasts(restrict(z, "all"), n, "mix", "wide")):
            answer = solve(s, w, n)
            check(np.array_equal(answer.start[0], y.starts[i, index]))
            check(np.array_equal(answer.gain[0], y.gain[i, index]))
            check(0 < len(w) <= 256 and w.min() > 0 and w.max() <= 2**31 - 1)
            cells.append(np.column_stack([s, w]).astype("<i4"))
            counts.append(len(w))
            count += 1
        check(count == 30)
        order.append((int(m["book"]), n))
    check(len(order) == 60 and len(cells) == 1800 and sum(counts) == 460075)
    with (OUT / "bind-inputs.npz").open("xb") as f:
        np.savez_compressed(
            f,
            books=np.array(order, "<i4"),
            index=np.r_[0, np.cumsum(counts)].astype("<i4"),
            phrases=np.vstack(cells),
        )
    print("verified", len(order), len(cells), sum(counts))


if __name__ == "__main__":
    collect()
