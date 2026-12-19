from collections import defaultdict

import numpy as np
import pandas as pd
import pytest

from experiments import race_times as timing


def invoice():
    a = defaultdict(list)
    tag = "race_live_pilot_"
    a["words_front_pilot"].append(dict(book=16, n=65, request=10.0, build=100.0))
    for start, n in ((0, 32), (32, 32), (64, 1)):
        a["words_front_pilot_blocks"].append(dict(book=16, start=start, n=n, total=3.0))
    for slot, (role, name, width, gain) in enumerate(
        [
            ("fixed96", "fixed96", 96, 0.8),
            ("zero", "zero", 0, 0.4),
            ("cap4", "buy4/tree_blend-two", 24, 0.56),
        ]
    ):
        a[tag + "plan"].append(dict(role=role, method=name))
        spec = dict(book=16, method=name)
        first = 8 if width == 24 else width
        for start, n in ((0, 32), (32, 32), (64, 1)):
            a[tag + "blocks"].append(
                dict(
                    **spec,
                    start=start,
                    n=n,
                    seconds=1 + width / 96,
                    verify=width / 96,
                    slot=slot,
                    tokens=n * width * 120,
                    padded=n * width * 128,
                    quota=n * 24 * 120 if width == 24 else -1,
                    available=n * 96 * 120,
                    initial=first * n,
                    reads=width * n,
                    skips=n if not width else 0,
                    rounds=(2 if first == 8 else int(width != 0)),
                    planning=0.1,
                    other=0.9,
                    response=100,
                    load=0.5,
                )
            )
        for i in range(65):
            a[tag + "cases"].append(dict(**spec, index=i, first=first, width=width))
        for mode in ("single", "nested"):
            for subset in ("primary", "four", "one", "corrected", "denominator"):
                seconds = 3 * (1 + width / 96)
                warm = seconds + 1.5 + 10.0
                a[tag + "books"].append(
                    dict(
                        **spec,
                        n=65,
                        reads=width * 65,
                        initial=first * 65,
                        skips=65 if not width else 0,
                        seconds=seconds,
                        planning=0.3,
                        other=2.7,
                        response=300,
                        load=1.5,
                        request=10.0,
                        build=100.0,
                        cache=0.0,
                        verify=3 * width / 96,
                        bytes=0,
                        tokens=65 * width * 120,
                        padded=65 * width * 128,
                        warm=warm,
                        total=warm + 100.0,
                        mode=mode,
                        subset=subset,
                        count=65,
                        words=540,
                        complete=gain,
                        fraction=gain + 0.1,
                    )
                )
    return {k: pd.DataFrame(v) for k, v in a.items()}


def test_pooled_charges(monkeypatch):
    x = invoice()
    monkeypatch.setattr(timing, "read", x.__getitem__)
    _, roles, tables, groups, rows = timing.audit("pilot")
    diff, hull = timing.report(roles, tables, groups)
    assert len(rows) == 30
    c = next(
        r for r in diff if r["role"] == "cap4" and r["ref"] == "fixed96" and r["metric"] == "total"
    )
    assert c["value"] == pytest.approx(117.5 / 115.25)
    for h in hull:
        assert h["first"] == "zero" and h["second"] == "fixed96"
        assert h["right_weight"] == pytest.approx(0.25)
        assert h["lo"] == pytest.approx(0.09 if h["metric"] == "reward" else 0.06)
        assert np.isclose(h["lo"], h["hi"])


@pytest.mark.parametrize(
    "where,field", [("cases", "width"), ("books", "warm"), ("blocks", "quota"), ("blocks", "slot")]
)
def test_bad_billing(monkeypatch, where, field):
    x = invoice()
    t = x["race_live_pilot_" + where]
    t.loc[t.method.str.contains("buy"), field] = 0
    monkeypatch.setattr(timing, "read", x.__getitem__)
    with pytest.raises(AssertionError):
        timing.audit("pilot")
