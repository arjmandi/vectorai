import numpy as np

from src.caraway_stats import ci, cluster_boot
from src.tarragon_labels import BLOCK, DIRECT, KEEP, LIMIT, LOCAL, NAMES, PRIMARY, WIDE
from src.tarragon_stats import menus, paired


def test_controls_include_every_direct_planner():
    assert len(set(NAMES)) == 1040 and BLOCK == 520 and not DIRECT[PRIMARY]
    assert NAMES[PRIMARY] == "trained_full_solve_unit_128_joint"
    r = menus(PRIMARY)
    assert PRIMARY not in r["all"]
    assert np.array_equal(r["direct"], np.flatnonzero(LIMIT & DIRECT))
    assert np.array_equal(r["matched"], np.flatnonzero(LIMIT & DIRECT & WIDE & KEEP))
    assert set(r["previous"]) | set(r["current"]) == set(r["direct"])
    assert NAMES[r["one"][0]] == "trained_full_one_unit_128_joint"
    assert LOCAL[r["other_reader"][0]] == NAMES[PRIMARY].removeprefix("trained_")
    assert set(r["six_all"]) == set(range(len(NAMES))) - {PRIMARY}


def test_pooled_bootstrap_matches_direct_columns():
    n = 7
    rng = np.random.default_rng(1287)
    h = rng.integers(0, 2, (n, len(NAMES), 3))
    h[:, 100:800] = h[:, [100]]
    arr = np.column_stack([np.ones((n, 4), "i"), h.reshape(n, -1)])
    d = dict(
        names=np.asarray(NAMES), fields=np.array(["text"]), toy_counts=arr, toy_sum=h.sum(0)[None]
    )
    v = paired(d, "toy", {"fixed": PRIMARY}, draws=131)
    brute = 100 * cluster_boot(h, arr[:, 0], draws=131)
    mask = menus(PRIMARY)["direct"]
    baseline = brute[:, mask].max(1)
    target = brute[:, PRIMARY]
    diffs = {
        "48": target[:, 0] - baseline[:, 0],
        "mean": (target - baseline).mean(1),
        "fixed": target.mean(1) - brute[:, mask].mean(2).max(1),
    }
    for k, diff in diffs.items():
        row = next(r for r in v if r["against"] == "direct" and r["width"] == k)
        assert all(np.isclose(row[key], z) for key, z in ci(diff, 3).items())
        assert row["controls"] == len(mask)
