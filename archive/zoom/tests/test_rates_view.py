from itertools import product

import numpy as np
import pytest

from experiments.rates_grade import choose, evaluate
from src.absence import Example
from src.rates import compile_field
from src.rates_view import PRICES, View, aggregate, also, equality, moving, text


def test_toggles_exact():
    for n in range(1, 5):
        for event in product(range(-1, 2), repeat=2 * n):
            f = compile_field(event)
            changes = [0] * n
            prev = [False] * n
            for price in range(2, -4, -1):
                chosen = f.choose(price)
                for j in range(n):
                    word = any(u <= j < v for u, v in chosen)
                    changes[j] += int(word != prev[j])
                    prev[j] = word
            assert changes == moving(f.thresholds, f.partner).tolist()


def test_levels_and_letters():
    data = np.array([[5, 1], [-20, -20], [1, 5], [-5, 2], [4, 2]], "f")
    index = np.array([0, 3, 3, 5], "i")
    view = View(data, index, np.array([0, 4, 8, 0, 3]), np.array([3, 7, 10, 2, 7]))
    assert view.best == [((0, 10),), (), ((3, 7),)]
    assert view.level(6) == [((0, 10),), (), ()]
    assert view.level(0) == [((0, 3), (8, 10)), (), ((3, 7),)]
    assert all(
        r["tree"] == r["direct"] == r["sparse"] == r["reduced"] == 0 for r in view.verify(PRICES)
    )
    path, retention = view.audit(PRICES)
    assert path["loses"] == 1 and path["grid_cases"] == 1
    assert path["ever_lost"] == 1 and path["grid_lost"] == 1
    assert all(r["quoted"] <= r["displayed"] <= r["continuous"] for r in retention)
    assert text("Mia not Jo", view.level(0)[0]) == "Mia Jo"
    assert text("Mia not Jo", view.level(2)[0]) == "Mia not Jo"
    with pytest.raises(ValueError):
        view.audit([0, 1])


def test_replies():
    v = [((0, 3), (8, 10)), ()]
    assert also(v, [10, 6], 6, [((0, 10),), ((3, 7),)]) == v
    w = also(v, [10, 6], 5, [((0, 10),), ((3, 7),)])
    assert w == [v[0], ((3, 7),)]
    entries = [
        Example("role", "name", "title", "Mia not Jo", ("Mia", "Jo")),
        Example("role", "name", "title", "By Nell", ()),
    ]
    a, plain = evaluate(entries, w)
    assert a[:, :4].tolist() == [[1, 0, 1, 1], [0, 0, 1, 0]]
    assert plain == ["Mia Jo", "Nell"]
    with pytest.raises(ValueError):
        text("By Nell", ((1, 3), (0, 1)))


def test_select():
    menu = [
        dict(price=p, method=method, f1=score)
        for p, method, score in [
            (0, "two_0", 0.4),
            (100, "single", 0.4),
            (1, "uniform_1", 0.9),
            (-2, "uniform_-2", 0.9),
        ]
    ]
    assert choose(menu, False)["price"] == 1 and choose(menu, True)["method"] == "single"


def test_repeated_offsets():
    masks = np.array([True, False, True, True])
    assert aggregate(masks, np.array([0, 2, 2, 3, 4])).tolist() == [1, 0, 1, 1]
    a = np.array([0, 2, 2, 4]), np.array([0, 1, 4, 5])
    b = np.array([0, 0, 2, 4]), np.array([0, 1, 4, 5])
    assert equality(a, b) == 2
