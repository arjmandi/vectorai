"""Check ranking, rate and separate choices without reading a source."""

from copy import deepcopy

import pytest
from feed_fit import FORMAT
from feed_wire import DIRECT, FIELDS, PROGRAMS
from refresh_fit import BASE, verify_row


def test_selections():
    assert FORMAT.programs == PROGRAMS and set(FORMAT.fields).isdisjoint(FORMAT.direct)
    assert set(FORMAT.programs) == set(DIRECT).union(FIELDS)
    assert len(BASE.programs) == 8 and BASE.cap == 448 and BASE.fields == ()
    rate = dict(header=12, regions=250, interval=1232, signs=1544, extra=1544, padding=0, prefix=0)
    row = dict(
        records={k: dict(rate=rate, loss=i) for i, k in enumerate(PROGRAMS)},
        selected=DIRECT[0],
        selected_field=FIELDS[0],
    )
    verify_row(row, True, FORMAT)
    for k, v in [("selected", DIRECT[1]), ("selected_field", FIELDS[1])]:
        with pytest.raises(ValueError):
            verify_row(dict(row, **{k: v}), True, FORMAT)
    for k in ("header", "regions", "interval", "prefix", "extra"):
        bad = deepcopy(row)
        bad["records"]["prior"]["rate"][k] += 1
        with pytest.raises(ValueError):
            verify_row(bad, True, FORMAT)
