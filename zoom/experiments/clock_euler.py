"""Independent changes of integration accuracy at fixed physical times and fixed top-set size."""

import numpy as np
import pandas as pd

from src.data import RESULTS

from .clock_tune import WIDTH, setup
from .common import write


def panel(parts):
    g = np.random.default_rng(70674)
    ids = []
    offset = 0
    for _, _, n in parts:
        ids.extend(g.choice(n, min(8, n), replace=False) + offset)
        offset += n
    return np.array(ids)


def generate():
    f, q, parts, _ = setup("library")
    ids = panel(parts)
    modes = []
    records = []
    answers = []
    for t in (1, 16, 256):
        exact = np.exp(-f.r * t)
        for count in (0, t, t * 2, t * 4, t * 16, t * 64, t * 256, t * 1024):
            kernels = exact if not count else (1 - f.r * (t / count)) ** count
            powers = kernels - exact
            selections = []
            for base in range(0, len(ids), 32):
                inputs = q[ids[base : base + 32]]
                if not count:
                    trial = f.canonical((inputs * exact) @ f.z.T)
                    direct, gaps = f.kernel.sets(trial, WIDTH)
                    actual = trial
                else:
                    actual = f.canonical((inputs * kernels) @ f.z.T)
                    trial = f.canonical((inputs * exact) @ f.z.T)
                    direct, gaps = f.kernel.sets(trial, WIDTH)
                leaders, _ = f.kernel.sets(actual, WIDTH)
                selections.append(leaders)
                observed = abs(actual - trial).max(1)
                bound = np.linalg.norm(inputs * powers, axis=1) * f.radius
                padding = 5e-12
                if np.any(observed > bound + padding):
                    raise ArithmeticError("Euler error exceeded the analytic envelope")
                for i, (ref, pred) in enumerate(zip(direct, leaders, strict=True)):
                    lost = np.count_nonzero(~np.isin(ref, pred))
                    proved = gaps[i] > 2 * (bound[i] + padding)
                    if proved and lost:
                        raise ArithmeticError("Incorrect top set on certified case")
                    records.append(
                        dict(
                            probe=ids[base + i],
                            time=t,
                            steps=count,
                            bound=bound[i],
                            error=observed[i],
                            lost=lost,
                            retained=1 - lost / WIDTH,
                            changed=bool(lost),
                            certified=proved,
                            gap=gaps[i],
                        )
                    )
            modes.append((t, count))
            answers.append(np.concatenate(selections))
            print(t, count, round(abs(powers).max(), 8), flush=True)
    np.savez_compressed(
        RESULTS / "clock_euler.npz", queries=ids, modes=modes, ranks=np.stack(answers)
    )
    write("clock_euler_rows", records)


def report():
    from .clock_data import read
    from .hop_eval import Evidence
    from .volume_data import full, gold

    _, _, q, parts = read("library")
    with np.load(RESULTS / "clock_euler.npz") as f:
        ids = f["queries"]
        values = f["ranks"]
        modes = f["modes"]
    assert np.array_equal(ids, panel(parts))
    grades = np.zeros((len(modes), len(ids)))
    active = np.zeros(len(ids), bool)
    begin = 0
    pos = 0
    for j, m, n in parts:
        doc = full(j)
        y = gold(j)
        e = Evidence(doc, y)
        for t in np.flatnonzero((ids >= pos) & (ids < pos + n)):
            i = ids[t] - pos
            required = [np.array(y["aligned"][k], int) + begin for k in y["target"][i]]
            covered = sum(np.isin(values[:, t], item).any(1) for item in required)
            grades[:, t] = covered / len(required)
            active[t] = j != 37 and e.aligned[i]
        begin += m
        pos += n
    assert len(q) == pos
    table = pd.read_csv(RESULTS / "clock_euler_rows.csv")
    logs = []
    for y, (t, k) in zip(grades, modes, strict=True):
        row = table[(table.time == t) & (table.steps == k)]
        np.testing.assert_array_equal(row.probe, ids)
        if k == 0:
            baseline = y
        logs.append(
            dict(
                time=t,
                steps=k,
                n=len(ids),
                primary=active.sum(),
                bound=row.bound.max(),
                error=row.error.max(),
                mean_error=row.error.mean(),
                changed=row.changed.sum(),
                mean_recall=row.retained.mean(),
                certified=row.certified.sum(),
                complete=np.mean(y[active] == 1.0),
                fraction=np.mean(y[active]),
                improved=np.sum((y > baseline) & active),
                worse=np.sum((y < baseline) & active),
            )
        )
    write("clock_euler", logs)
    print(
        pd.DataFrame(logs)[
            ["time", "steps", "error", "changed", "certified", "improved", "worse"]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    generate()
    report()
