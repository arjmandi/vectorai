from types import SimpleNamespace

import numpy as np

from src.azalea_display import MENUS
from src.azalea_grade import groups, readout, select
from src.azalea_scope import Guard
from src.guten import Shelf


def test_source_boundaries_are_real():
    shelf = Shelf.build(["We left.", "He stayed. We did not."])
    guard = Guard.from_shelf(shelf)
    mark = SimpleNamespace(target="left. he", original=0)
    assert readout(shelf, guard, ((1, 3),), mark, [])[0] == 0
    mark = SimpleNamespace(target="he stayed.", original=1)
    result = readout(shelf, guard, ((0, 4),), mark, [(2, 4, 1)])
    assert result[:3].tolist() == [1, 4, 2]
    assert readout(shelf, guard, ((2, 3), (4, 7)), mark, [(2, 4, 1)])[0] == 0


def test_selection():
    flags = groups(MENUS)
    all_joint = np.flatnonzero(flags["chosen"])
    counts = np.full((len(MENUS), 3), 100)
    counts[all_joint[0]] = [150, 120, 99]
    counts[all_joint[1]] = [101, 103, 101]
    counts[all_joint[2]] = [101, 103, 101]
    counts[flags["additional"]] = 160
    d = select(counts)
    assert d["policy"] == MENUS[all_joint[1]]
    assert d["minimum"] == 1 and d["margin"] == 5
