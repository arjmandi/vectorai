"""Score unconditional numerical quality. The language model has no access to the evaluator."""

import json

import numpy as np
import torch

from src.field import analytic, basis, exact_coeff, exact_root, generate, load, regress, solve_grid

from .common import DATA, OUT, RESULTS, write


def parse(answer, n):
    try:
        g = np.array(json.loads(answer), dtype=np.float32)
    except (ValueError, TypeError):
        return None
    if g.shape != (n,) or not np.isfinite(g).all():
        return None
    return g


def main():
    torch.set_num_threads(3)
    model = load()
    reg = load(OUT / "regression.npz")
    pp = json.loads((DATA / "field_prompts.json").read_text())
    answers = json.loads((RESULTS / "field_llm.json").read_text())
    rows = []
    report = []
    fields = [
        "valid",
        "velocity_mae",
        "root_error",
        "strict_decrease",
        "inward",
        "sign_ok",
        "repeated_grid",
        "negative_grid",
    ]
    for i, (prompt, sample) in enumerate(zip(pp, answers, strict=True)):
        assert sample["row"] == i
        n = prompt["nodes"]
        x = np.linspace(-1, 1, n, dtype="f")
        p = np.array([prompt["bias"]], dtype="f")
        direct = analytic(p, x)
        target = exact_root(p)[0]
        for name, value in [
            ("Qwen", parse(sample["answer"], n)),
            ("ddim", (generate(model, p) @ basis(n))[0]),
            ("regression", (regress(reg, p) @ basis(n))[0]),
            ("interpolation", (exact_coeff(p) @ basis(n))[0]),
            ("analytic", direct),
            ("minus_z", -x),
        ]:
            row = dict(
                row=i,
                model=name,
                nodes=n,
                book=prompt["book"],
                question=prompt["question"],
                passage=prompt["passage"],
                target=target,
            )
            row.update(dict.fromkeys(fields, ""))
            row["valid"] = int(value is not None)
            if value is not None:
                est = solve_grid(value)
                row.update(
                    velocity_mae=float(np.mean(abs(value - direct))),
                    root_error=float(abs(est - target)),
                    strict_decrease=int(np.all(np.diff(value) < 0)),
                    inward=int(value[0] >= 0 >= value[-1]),
                    sign_ok=int(np.sign(est) == np.sign(target)),
                    repeated_grid=int(np.allclose(value, x)),
                    negative_grid=int(np.allclose(value, -x)),
                )
            rows.append(row)
    for n in (5, 17):
        for name in dict.fromkeys(r["model"] for r in rows):
            batch = [r for r in rows if r["nodes"] == n and r["model"] == name]
            report.append(
                dict(
                    model=name,
                    nodes=n,
                    n=len(batch),
                    **{f: float(np.mean([r[f] for r in batch if r[f] != ""])) for f in fields},
                )
            )
    write("field_details", rows)
    write("field_comparison", report)
    for r in report:
        print(r["model"], r["nodes"], *[round(r[x], 6) for x in fields])


if __name__ == "__main__":
    main()
