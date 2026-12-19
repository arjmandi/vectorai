import pytest

mx = pytest.importorskip("mlx.core")


@pytest.mark.parametrize("size", [32, 192])
def test_menu(size):
    from src.match_menu import chart, pilot
    from src.match_writer import Fold, Match, Repack, Route

    menu = pilot(size)
    names = chart(menu)
    assert len(names) == 43
    seen = set(names[:4])
    for item in menu:
        if isinstance(item, (Fold, Repack, Route)):
            assert item.parent in seen
        if isinstance(item, Match):
            assert item.size == size
        seen.add(item.name)
    with pytest.raises(ValueError):
        pilot(43)
    with pytest.raises(ValueError):
        chart([menu[0], menu[0]])


def test_drift():
    from experiments.match_trial import checks
    from src.match_menu import chart, pilot

    menu = pilot()
    names = chart(menu)
    rows = [dict(name=t, logits=[1.0, 2.0, 3.0, 4.0]) for t in names]
    x = dict(article=0, n=1, calls=rows, writer=dict(methods={t: {} for t in names}))
    assert all(t["max_drift"] == 0 for t in checks(x, menu))
    rows[names.index("no_pad")]["logits"][0] = 9.0
    with pytest.raises(ArithmeticError):
        checks(x, menu)
