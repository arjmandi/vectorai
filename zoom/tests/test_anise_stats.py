import numpy as np

from src.anise import FROZEN, OPTIONS, POLICY
from src.anise_stats import menus, pack, pairs, selected, view
from src.fennel import NAMES


def test_selections_and_paired_envelope():
    new = np.zeros((4, len(OPTIONS), 3), "i")
    old = np.zeros((4, len(NAMES), 3), "i")
    new[0, FROZEN, :] = 1
    old[0, 0, 0] = 1
    old[1, 2, 1:] = 1
    stream = (
        (str(j // 2), False, dict(text=x, n=np.ones_like(x)), dict(text=y))
        for j, (x, y) in enumerate(zip(new, old, strict=True))
    )
    original = dict(
        columns=np.array(["text"]), val_sum=old.sum(0)[None, :, :], val_counts=np.zeros((2, 1))
    )
    data = pack(stream, original, "val")
    _, n, v = view(data, "val")
    assert n.tolist() == [2, 2] and v.sum() == 6
    use = selected(data)
    assert use["three"] == FROZEN
    for k, i in use.items():
        assert OPTIONS[i][0].limits == k and OPTIONS[i][0].candidate
        assert POLICY[i].endswith("_joint")
        assert i not in menus(i)["direct"] and i not in menus(i)["all"]
    results = pairs(data, "val", use, draws=500)
    item = {
        row["width"]: row
        for row in results
        if row["design"] == "three" and row["against"] == "direct"
    }
    assert item["mean"]["delta"] == 0 and item["fixed"]["delta"] > 0
