from itertools import product
from random import Random

import numpy as np

from src.bluebell import choose, paths, prompts
from src.freesia import message
from src.lilac import Input


def test_exact_conditional_knapsack():
    rng = Random(81)
    for n in range(1, 8):
        for _ in range(10):
            costs = [rng.randrange(1, 20) for _ in range(n)]
            scores = [rng.randrange(1, 20) for _ in range(n)]
            prior = tuple(i for i in range(n) if rng.random() < 0.25)
            budget = sum(costs[i] for i in prior) + rng.randrange(1, 40)
            selected = choose(costs, scores, prior, budget)
            best = max(
                (sum(v * t for v, t in zip(scores, bits, strict=True)), bits)
                for bits in product((0, 1), repeat=n)
                if all(bits[i] for i in prior)
                and sum(a * b for a, b in zip(costs, bits, strict=True)) <= budget
            )
            assert selected == tuple(np.flatnonzero(best[1]))


def test_closed_sentences_and_utf8_positions():
    a = "  Café éclair. " + ("Seven " * 47) + "people never left Paris.     Eliza jumped high.\n"
    x = Input(a, "Did people leave Paris?")
    p = paths(x)
    assert p[0].count == p[0].cues == 0 and p[0].bits == ()
    assert p[1].cues == 0 and len(p[1].bits) == 2 and "[...]" in p[1].rendered()
    assert p[2].bits == p[3].bits == (a,) and p[2].cues == 1
    assert prompts(x.question, p[3].bits)[0][0] == message(x.question, (a,))


def test_long_negative_defers_whole_claim():
    x = Input("No " + "long " * 120 + "quote.", "What happened?")
    v = paths(x)
    assert v[2].bits == () and v[3].cues == 1
    assert all(len(prompts(x.question, t.bits)) == 7 for t in v)
