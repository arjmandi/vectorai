import pytest

from src.accord import FIXED, fixed
from src.accord_fixed import columns, encode, validate
from src.overtake import PREMIUMS
from src.trail import Access
from tests.test_accord import fixture


@pytest.mark.parametrize("seed", range(3))
def test_exact_columns(seed):
    base, raw, _, _ = fixture(seed)
    from tests.test_rescue import inventory

    book = inventory(seed)[3]
    items = {}
    for u, v in PREMIUMS:
        items.update(fixed(base, u, v, Access(raw)))
    counts, table = encode(book, base.y, items)
    for k, current in zip(FIXED, columns(counts, table), strict=True):
        a = items[k]
        assert current == book.columns(book.score(a.act.mask, a.code))
    for j in (0, 2, 3, 4, 5, 6):
        altered = table.copy()
        altered[0, 2, j] += 1
        with pytest.raises(ValueError):
            validate(counts, altered)
