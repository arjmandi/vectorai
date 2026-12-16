"""Freeze every purchase and displayed answer before reading the outcomes."""

from time import perf_counter

import numpy as np

from src.edge_data import digest
from src.surplus import PRICES, ROOTS
from src.surplus_run import Reply, fixed, route, validate
from src.vertex_study import verify

from .common import write
from .damage_inputs import records
from .jury_choose import observed, sequence
from .jury_fit import data_for
from .jury_inputs import PANELS
from .surplus_fit import paths
from .surplus_scores import HOME, fingerprint


def policy(panel, data):
    verify("SURPLUS-FIT-" + panel.upper() + ".sha256")
    fn = HOME / f"{panel}-policy.npz"
    if {digest(fn)} != {r["archive"] for r in records("surplus_fit_" + panel)}:
        raise ValueError("Check pricing archive")
    with np.load(fn) as f:
        if not np.array_equal(f["ids"], data["ids"]) or not np.array_equal(
            f["order"], paths(panel)
        ):
            raise ValueError("Response order mismatch")
        return f["lines"], f["forecast"], f["controls"]


def requests(panel, raw, data):
    order = paths(panel)
    n = len(data["ids"])
    total = n * len(order)
    opening, threshold, controls = policy(panel, data)

    def ask(step, i):
        row, j = np.divmod(i, len(order))
        col = order[j, step]
        v = raw["single"][row, col]
        s = np.where(raw["empty"][row, col], 0.0, np.clip(v, 0.0, 1.0))
        return s, row, col

    for code, p in enumerate(PRICES):
        for method in ROOTS:
            if method == "jump" and code:
                continue
            paid = np.zeros((total, 3), bool)

            def buy(step, i, code=code, paid=paid):
                if not len(i) or np.any(paid[i, step]) or len(np.unique(i)) != len(i):
                    raise ArithmeticError("Duplicate or empty call")
                if step and (not paid[i, 0].all() or paid[i, step:].any()):
                    raise ArithmeticError("Incorrect stage")
                paid[i, step] = True
                s, row, col = ask(step, i)
                if step == 0:
                    return Reply(
                        s, known=data["known"][row, col], lines=opening[i], cut=controls[i, code]
                    )
                if step == 1:
                    return Reply(s, threshold=threshold[i, 0])
                return Reply(s)

            start = perf_counter()
            display, decision = route(total, method, p, buy)
            elapsed = perf_counter() - start
            if not np.array_equal(display >= 0, paid):
                raise ArithmeticError("Missing or unreported purchase")
            yield f"{method}_{code}", method, code, 0, display.reshape(n, -1, 3), decision, elapsed


def choices(panel, data, raw):
    yield from requests(panel, raw, data)
    for count, order in [(3, paths(panel))] + ([(4, sequence(panel))] if panel == "given" else []):
        for mask in range(1, 1 << count):
            start = perf_counter()
            outcomes = fixed(raw, order, mask)
            elapsed = perf_counter() - start
            for name, display in outcomes.items():
                yield f"fixed_{count}_{mask}_{name}", name, -1, mask, display, None, elapsed


def main():
    verify("SURPLUS-APPLY-CODE.sha256")
    logs = []
    for panel in PANELS:
        data = data_for(panel)
        raw = observed(panel, data)
        result = {}
        for key, method, index, mask, display, rule, elapsed in choices(panel, data, raw):
            paid = validate(display)
            if key in result:
                raise ValueError("Duplicate policy")
            result[key] = display.astype("i1")
            counts = [0] * 5
            if rule is not None:
                counts = np.bincount(np.minimum(rule, 4), minlength=5).tolist()
            logs.append(
                dict(
                    panel=panel,
                    key=key,
                    method=method,
                    price=PRICES[index] if index >= 0 else -1.0,
                    mask=mask,
                    views=display.shape[-1],
                    n=display.shape[0],
                    paths=display.shape[1],
                    calls=int(paid.sum()),
                    stop=counts[0],
                    skip=counts[1],
                    middle=counts[2],
                    all_three=counts[3],
                    conditional=counts[4],
                    seconds=elapsed,
                    digest=fingerprint(result[key]),
                )
            )
        np.savez_compressed(HOME / f"{panel}-calls.npz", **result)
        print(panel, len(result), flush=True)
    write("surplus_decisions", logs)


if __name__ == "__main__":
    main()
