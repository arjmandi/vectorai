from types import SimpleNamespace

import numpy as np

from src.caraway_scope import boundaries
from src.nutmeg import Structure
from src.nutmeg_place import DIRECT, FOCUS, INDEX, NAMES, NESTED, layouts, pages
from src.oregano_display import MAPS, MENU


def test_relevant_new_menu_has_direct_opposition():
    assert len(set(NAMES)) == 1316
    assert len(NAMES) - len(INDEX[:, :2].ravel()) == 940
    assert not DIRECT[FOCUS] and NESTED[FOCUS]
    assert DIRECT[INDEX[0]].all() and DIRECT[~NESTED].all()


def test_same_costs_and_mass_on_a_guarded_boundary():
    words = ("only " + "same " * 240).split()
    ids = np.arange(len(words))
    p = SimpleNamespace(
        w=words,
        ids=ids,
        bits=boundaries(words, ids),
        a=np.array([0, 5]),
        b=np.array([5, len(words)]),
        cs=np.array([[0, 5, 1], [5, len(words), 1]]),
    )
    g = Structure.make(p)
    world = pages(g.guards)
    assert world[-1] is world[5]
    w = np.zeros(len(ids))
    w[23] = 1

    def score(x):
        covered = ((x[..., 0] <= 23) & (x[..., 1] > 23)).any(-1)
        return np.broadcast_to(covered.astype(float), (3, 2, *covered.shape))

    forecast = SimpleNamespace(unit=((23, 24),), maps=dict.fromkeys(MAPS, w), evaluate=score)
    runs, _, v, locked = layouts(world, forecast, ids)
    assert runs.shape == (7, len(MENU), 3, 3, 2)
    assert not v[1].any() and v[5].all()
    assert not locked[1] and locked[5]
