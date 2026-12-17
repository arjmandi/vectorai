import numpy as np

from experiments.glide_live import TASKS
from experiments.glimpse_score import observations
from src.glide_live import Live, reference, verify
from src.glimpse import prepare
from src.glimpse_policy import Panel
from src.glimpse_read import SELECTORS, STAGES


def test_service():
    rng = np.random.default_rng(42)
    model = {mode + "0": rng.normal(size=(5, 2, b - a)) for mode, (a, b) in STAGES.items()}
    old = dict(models={m: m + "0" for m in STAGES})
    rules = {m: dict(free=[4, 3, 2, 1], shared=[1.5] * 4, repair=[-1, -1, 3, 3]) for m in SELECTORS}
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
        "fish " * 24,
        "sea " * 96,
    ]
    obs = observations(
        "test", "26", book, prompts, np.array([0, 0, 0, 0, 1, 1, 1, 1]), model, old["models"]
    )
    p = Panel.load(obs)
    expected = {}
    live = {}
    for method in SELECTORS:
        s = Live(book, method, model.get(old["models"].get(method)), rules[method])
        for task in TASKS:
            expected[method + "_" + task] = reference(p, method, old, rules, task)
            live[method + "_" + task] = [s.serve(q, task) for q in prompts]
    rows = verify("26", prompts, np.arange(len(prompts)), live, expected)
    for r in rows:
        assert r["error"] < 1e-10
        assert r["wrong"] + r["visits"] + r["cost"] + r["stage"] + r["gates"] == 0
