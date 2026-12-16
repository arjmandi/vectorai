"""Bit-exact decisions from partially revealed learned gradients and direct solutions."""

import sys
from time import perf_counter

import numpy as np
import pandas as pd

from src.cube_decision import PRIMARY
from src.cube_models import recover, split_blocks
from src.cube_precision import choose, encode, matrix, transmit
from src.cube_table import read
from src.vertex_study import verify

from .common import write
from .cube_compare import inputs


def run(phase):
    verify("CUBE-PRECISION-PLAN.sha256")
    verify("CUBE-PRECISION-CODE.sha256")
    verify(f"CUBE-{phase.upper()}-REPLIES.sha256")
    verify(f"CUBE-{phase.upper()}-LEARNED.sha256")
    verify(f"CUBE-{phase.upper()}-RESULTS.sha256")
    table = read(phase)
    prefix = f"cube_{phase}_"
    all_data = inputs(prefix, table)[0]
    floating = recover(all_data)["field"]
    logs, final = [], []
    for group, _, test in split_blocks(table.book, phase == "pilot"):
        money = table.price[test]
        budget = int(money[:, 15].sum()) * PRIMARY // 100
        ordinary = choose(money, floating[test], budget)
        g = all_data["edge"][test]
        target, actual = None, None
        for kind in ("field", "direct"):
            begin = perf_counter()
            c = encode(g, kind)
            write_s = perf_counter() - begin
            w, scale, _ = matrix(kind)
            exact = c.integers @ w.T
            d = c.denominator * scale
            if target is None:
                target = exact[:, 1:].copy()
                denom = d
            elif not np.array_equal(exact[:, 1:] * denom, target * d):
                raise ArithmeticError("Direct and integrated objectives differ")
            z = np.asarray(exact[:, 1:] / d, dtype=float)
            y = floating[test, 1:] - floating[test, 1:2]
            err = float(np.max(np.abs(z - y)))
            if err > 1e-12:
                raise ArithmeticError("Projection mismatch")
            for adaptive in (False, True):
                start = perf_counter()
                history, decisions, exact_s = transmit(c, money, budget, adaptive)
                elapsed = perf_counter() - start
                if actual is None:
                    actual = decisions
                elif not np.array_equal(actual, decisions):
                    raise ArithmeticError("Transmissions disagree")
                logs.extend(dict(group=group, **log) for log in history)
                row = history[-1]
                changed = np.sum(ordinary.index != decisions)
                original = table.f1[test, ordinary.index]
                revised = table.f1[test, decisions]
                final.append(
                    dict(
                        group=group,
                        n=len(test),
                        kind=kind,
                        adaptive=int(adaptive),
                        bits=row["bits"],
                        return_bits=row["feedback"],
                        full=row["full"],
                        total=row["bits"] + row["feedback"],
                        actions=4 * len(test),
                        rounds=len(history),
                        width=c.width,
                        maximum=row["highest"],
                        risk0=history[0]["regret"],
                        conflict0=history[0]["conflict"],
                        error=err,
                        changed=changed,
                        price=row["price"],
                        before=ordinary.paid,
                        answer_shift=float(np.sum(revised - original)),
                        encoding=write_s,
                        ordinary=exact_s,
                        forward=elapsed - exact_s,
                        centers=sum(h["solve_s"] for h in history),
                        adversaries=sum(h["guard_s"] for h in history),
                    )
                )
        print(phase, group, len(test), len(logs), flush=True)
    write(prefix + "rounds", logs)
    write(prefix + "transmitted", final)
    group = pd.DataFrame(final).groupby(["kind", "adaptive"])
    summary = []
    for (name, adaptive), data in group:
        summary.append(
            dict(
                kind=name,
                adaptive=adaptive,
                books=len(data),
                n=data.n.sum(),
                bits=data.bits.sum(),
                return_bits=data.return_bits.sum(),
                total=data.total.sum(),
                full=data.full.sum(),
                actions=data.actions.sum(),
                fraction=data.total.sum() / data.full.sum(),
                mean=data.total.sum() / data.n.sum(),
                rounds=data["rounds"].mean(),
                most=data["rounds"].max(),
                width=data.maximum.max(),
                changed=data.changed.sum(),
                error=data.error.max(),
                answer_shift=data.answer_shift.sum() / data.n.sum(),
                encoding=data.encoding.sum(),
                ordinary=data.ordinary.sum(),
                forward=data.forward.sum(),
                centers=data.centers.sum(),
                adversaries=data.adversaries.sum(),
            )
        )
    write(prefix + "transfer", summary)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    run(sys.argv[1])
