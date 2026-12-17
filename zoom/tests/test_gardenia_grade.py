from types import SimpleNamespace

import numpy as np
from scipy.special import expit

from src.gardenia_display import MENUS, policy_names
from src.gardenia_grade import groups, losses, select
from src.gardenia_model import MODES, estimates


def test_select():
    z = np.zeros((225, 3), "i")
    z[MENUS.index("full_signed_detail__independent")] = [1, 2, 3]
    z[MENUS.index("full_joint_detail__coupled")] = [200, 1, 1]
    z[MENUS.index("full_flow_blend__coupled")] = [1, 2, 3]
    result = select(z)
    assert result["policy"] == "full_flow_blend__coupled" and result["minimum"] == 0
    m = groups(policy_names(result["policy"]))
    assert int(m["control"].sum()) == 165 and int(m["chosen"].sum()) == 6


def test_losses_include_repeated_occurrences():
    p = np.array([[0, 1], [1, 2], [0, 2]])
    rates = np.array([0.5, 0.4, -0.3])
    a, proof = estimates(p, expit(rates), expit(rates - 1.0), -rates)
    out = {
        "ptr": np.array([0, 3, 6]),
        "pairs": np.vstack([p, p]),
        "intervals": np.vstack([p, p]) * 10,
    }
    for k in MODES:
        out[k + "_logits"] = np.tile(rates, (2, 1)).reshape(-1, 1)
        out[k] = np.vstack([a, a])
        out[k + "_detail"] = np.array(
            [
                (j, x.gap, x.steps, x.faces, x.objective)
                for _ in range(2)
                for j, x in enumerate(proof)
            ]
        )
    rows = losses("book", out, SimpleNamespace(spans=([(0, 2, 0), (12, 17, 0)], [])))
    assert all(v["coherent"] == 1 and v["questions"] == 2 and v["repeated"] == 1 for v in rows)
    assert all(v["law"] == 2 for v in rows if v["forecast"] in ("joint", "flow"))
