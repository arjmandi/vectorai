from experiments.scope_pair_fit import validation
from src.rays import ARMS, FORMATS, Score, select
from src.scope_pair import WRITERS


def test_identical_calibration_choices():
    rows = []
    for t in FORMATS:
        for i, arm in enumerate(ARMS):
            for r in (128, 512) if arm.field else (0, 128, 512):
                for p in (-1, 1e-6, 1.0e-4, 0.01, 1.0):
                    tag = f"{t}_{arm.name}_{r}_{p}"
                    value = float((i + 2) * (r + 2) % 7)
                    rows.append(Score(tag, t, arm.name, arm.field, r, p, value, 1, 1, 1, None))
    choices = select(rows)
    limited = validation([r for r in reversed(rows) if r.width == 256])
    assert tuple(limited) == WRITERS
    for name in WRITERS:
        assert choices[name] is limited[name]
