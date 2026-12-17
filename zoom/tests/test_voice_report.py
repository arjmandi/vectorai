import numpy as np
import pytest

from experiments.voice_report import KEYS, analyze
from src.voice_menu import PAST, validation


def test_public():
    names = (*PAST, *validation())
    main = "balance_backward_50_100"
    control = "own_forward_50_50"
    blocks = []
    for n in (1, 3, 7):
        x = np.full((n, len(names), 3, len(KEYS)), 0.5)
        x[:, names.index(main), :, 0] = 0.6
        x[:, names.index(control), :, 0] = 0.55
        x[:, names.index(main), 0, 1] = 0.498
        x[:, names.index(main), 1:, 1] = 0.502
        blocks.append(x)
    choice, results = analyze(names, blocks, {}, None, 100)
    assert choice == dict(main=main, control=control)
    assert results["goals"][0]["lower"]
    first, second = results["direct"][:2]
    assert first["passed"] and first["average"] == pytest.approx(0.05)
    assert not second["passed"] and second["low"] > 0
    for b in blocks:
        b[:, names.index(main), :, 0] = 0.47
    fixed, r = analyze(names, blocks, {}, choice, 100)
    assert fixed == choice and not r["goals"][0]["observed"]
    assert not r["direct"][0]["passed"]
