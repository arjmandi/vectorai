"""Compare sealed, universally valid policies against real and idealized responses."""

import numpy as np

from src.carry import MARGIN, METHODS, compare_order, evaluate, observed_view, verify
from src.carry_grade import charges, comparison, costs, quality
from src.edge_data import digest
from src.rooted_features import patterns
from src.rooted_law import mix, posterior, rank
from src.vertex_data import titles
from src.vertex_study import verify as sealed

from .carry_plan import EXAMS, THRESHOLD, charge, outcomes, policy_file, source
from .common import write
from .rooted_data import read, tab
from .rooted_policy import leads
from .rooted_select import params


def policies():
    for item in ("PLAN", "SOLVER", "THRESHOLD", "GRADE", "ROUTES"):
        sealed(f"CARRY-{item}.sha256")
    chosen = tab("carry_threshold")
    if len(chosen) != 1 or float(chosen[0]["threshold"]) != THRESHOLD:
        raise ValueError("Changed development decision")
    rows = tab("carry_policies")
    if tuple(int(x["book"]) for x in rows) != titles("test"):
        raise ValueError("Incomplete routes")
    for row in rows:
        if digest(policy_file(int(row["book"]))) != row["sha256"]:
            raise ValueError("Changed decision transcript")
    return rows


def controls(x, orders, d, p):
    """Provide each control at *exactly* the number of items shown by the adaptive reader."""
    s = x.scores
    v = mix(s, d["conditioned"], p["conditioned"][0])
    model = posterior(s, d["pi"], v, p["mask"][1], p["conditioned"][1])
    output = {
        "blind": leads(model.blind(37)),
        "start": np.tile(np.arange(40), (len(s), 1)),
        "original": np.lexsort((x.ids, -x.original), axis=1)[:, :40],
    }
    for k in ("pairs", "local"):
        output[k] = leads(rank(mix(s, d[k], p[k][0]), 37))
    for k, t in output.items():
        np.testing.assert_array_equal(t[:, :32], orders[k])
    output["free"] = leads(rank(v[np.arange(len(s)), patterns(s[:, :3] >= 0)], 37))
    return output


def archive(x, orders, price, path, record):
    if (
        digest(path) != record["review"]
        or int(record["book"]) != x.book
        or int(record["n"]) != len(x.qs)
    ):
        raise ValueError("Label ledger mismatch")
    plans = {}
    with np.load(policy_file(x.book), allow_pickle=False) as t:
        for exam in EXAMS:
            for name, slack in MARGIN.items():
                key = f"{exam}_{name}"
                plans[exam, name] = verify(
                    orders["given"],
                    orders["mass"],
                    charge(exam, price),
                    slack,
                    t[key + "_r"],
                    t[key + "_a"],
                )
    return plans


def replay(x, orders, price, plans, observations, meta, alternate):
    results = {}
    paid = {}
    answers = []
    ideal = meta.support[:, :3] > 0
    machine = observations.astype(float) >= THRESHOLD
    for name, pred in (("machine", machine), ("free", x.scores[:, :3] >= 0)):
        for j in (0, 1, 2, 3):
            use = slice(None) if j == 3 else slice(j, j + 1)
            y = ideal[:, use]
            z = pred[:, use]
            answers.append(
                dict(
                    book=x.book,
                    reader=name,
                    bit=j if j < 3 else "all",
                    n=len(y),
                    calls=y.size,
                    correct=(y == z).sum(),
                    same=(y == z).all(1).sum(),
                    yes=z.sum(),
                    need=y.sum(),
                    both=(z & y).sum(),
                )
            )
    for (exam, name), plan in plans.items():
        state = patterns(machine if exam == "machine" else ideal)
        bill = costs(plan, state, charge(exam, price))
        paid[exam, name] = bill
        rows = np.arange(len(state))

        def grade(views):
            return evaluate(views, meta.support, meta.need, x.cost)

        for method in ("all", "adaptive"):
            i = METHODS.index(method)
            prefix = plan.known[rows, i, state]
            observations = observed_view(orders["given"], state, prefix)
            val = grade(observations)
            np.testing.assert_array_equal(val[:, :, 0], bill["items"][:, i, :])
            results[exam, name, "teacher" if method == "all" else method] = val
        if name in ("exact", "main"):
            count = bill["items"][:, METHODS.index("adaptive"), :]
            for key, order in alternate.items():
                out = grade(compare_order(order, count))
                np.testing.assert_array_equal(out[:, :, 0], count)
                results[exam, name, key] = out
    return paid, results, answers


def main():
    rows = policies()
    p = params()
    tasks = []
    values = []
    votes = []
    books = []
    needs = []
    for (x, orders, price, fn), ref, old in zip(
        source("test"), rows, tab("rooted_test_read"), strict=True
    ):
        plans = archive(x, orders, price, fn, ref)
        if int(old["book"]) != x.book:
            raise ValueError("Check prior logits")
        control = controls(x, orders, read(f"read-{x.book}", old["sha256"]), p)
        z, meta = outcomes(x, fn)
        tx, vals, ans = replay(x, orders, price, plans, z, meta, control)
        tasks.append(tx)
        values.append(vals)
        votes.extend(ans)
        books.append(meta.book)
        needs.append(meta.need)
        print("replay", x.book, len(meta.book), flush=True)
    records = {
        k: {v: np.concatenate([a[k][v] for a in tasks]) for v in tasks[0][k]} for k in tasks[0]
    }
    results = {k: np.concatenate([a[k] for a in values]) for k in values[0]}
    book = np.concatenate(books)
    need = np.concatenate(needs)
    bills, works = charges(records, book)
    checks = comparison(records, book)
    outputs = quality(results, book, need)
    for k, v in dict(
        costs=bills, works=works, paired=checks, quality=outputs, reviews=votes
    ).items():
        write("carry_" + k, v)
    for row in bills:
        if row["kind"] == "machine" and row["margin"] == "main":
            print(row["method"], row["pooled"], row["share"], row["factor"], flush=True)


if __name__ == "__main__":
    main()
