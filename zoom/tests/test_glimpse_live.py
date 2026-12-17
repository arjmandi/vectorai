import numpy as np
import pytest

from experiments.glimpse_live import arithmetic, compare, decisions, warm_services
from experiments.glimpse_score import observations
from src.glimpse import prepare
from src.glimpse_live import WORK, cut
from src.glimpse_policy import Panel
from src.glimpse_read import CAPS, SELECTORS, STAGES


@pytest.mark.parametrize("n", [1, 7, 23, 24, 25, 48, 96, 193, 319])
def test_cut(n):
    prompt = " \t" + "  \n".join(["a234−5"] * n) + "  "
    a = 0
    for j, k in enumerate(CAPS):
        b = cut(prompt, j, a)
        assert len(prompt[:b].split()) == min(k or n, n)
        a = b


def test_live():
    rng = np.random.default_rng(42)
    model = {mode + "0": rng.normal(size=(len(CAPS), 2, b - a)) for mode, (a, b) in STAGES.items()}
    chosen = dict(
        models={m: m + "0" for m in STAGES},
        stops={m: dict(first=i % 3, gap=2.0) for i, m in enumerate(SELECTORS)},
    )
    book = prepare(
        ["forest brook fish bridge sea", "warm brook noted today"],
        lambda d: np.full((len(d.keys), 2), [0.25, 0.04]),
    )
    prompts = [
        "bridge",
        "fish " + "today " * 231,
        "warm " * 37,
        "one " * 312,
        "fish warm " * 79,
        "noted brook " * 43,
    ]
    obs = observations(
        "test", "26", book, prompts, np.array([0, 0, 0, 1, 1, 1]), model, chosen["models"]
    )
    panel = Panel.load(obs)
    expected = decisions(panel, chosen)
    live = {}
    for method, s, _ in warm_services(book, chosen, model):
        for task in WORK:
            live[method + "_" + task] = [s.serve(p, task) for p in prompts]
    rows = compare("26", prompts, np.arange(len(prompts)), expected, live)
    for r in rows:
        assert r["error"] < 1e-10
        assert r["wrong"] + r["visits"] + r["cost"] + r["level"] == 0
    a, times = arithmetic("26", book, prompts, model["order0"], 1)
    assert a["feature"] < 1e-10 and a["changed"] == 0 and len(times) == 2
