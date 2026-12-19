"""Fixed schema, two grids on the same book equations. No answers, calculator or book included."""

import json

import numpy as np

from src.memory import get_level

from .common import BOOKS, DATA, TMP


def main():
    rows = []
    for b in BOOKS:
        m = get_level(b)
        s, x = m.params(np.load(TMP / f"{b}-questions.npz")["hidden"])
        rng = np.random.default_rng(763)
        for i in range(12):
            q = i * 3
            where = int(np.argmax(s[q])) if i % 2 else int(rng.integers(len(s[q])))
            bias = [round(float(t), 4) for t in x[q, where]]
            for r in (5, 17):
                prompt = (
                    "Return exactly one JSON array of "
                    + str(r)
                    + " decimal numbers. No prose, code or units. "
                    "Evaluate the velocity of the autonomous differential equation dz/dt = F(z), where "
                    "F(z) = -z + 0.7*tanh(b0+0.45*z) + 0.1*tanh(b1+0.45*z) + 0.1*tanh(b2+0.45*z) + 0.1*tanh(b3+0.45*z). "
                    "tanh is the hyperbolic tangent. Here [b0,b1,b2,b3] = "
                    + json.dumps(bias)
                    + ". "
                    "In the given order, compute F(z) for each z in "
                    + str(np.linspace(-1, 1, r).tolist())
                    + ". "
                    "Round each result to 4 decimal places. Output only the array."
                )
                rows.append(
                    dict(
                        book=b,
                        question=q + 1,
                        passage=where,
                        top=bool(i % 2),
                        bias=bias,
                        nodes=r,
                        prompt=prompt,
                    )
                )
    (DATA / "field_prompts.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
