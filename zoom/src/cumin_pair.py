"""Re-establish the title join and publish only anonymous title totals."""

import numpy as np

from .caraway_reader import WordReader
from .caraway_stats import DRAWS, SEED, ci, cluster_boot, group_ids, ordered
from .cumin import HOME, contexts, fold, integrate, select
from .cumin_train import arrays, performance, read_rows
from .guten import check
from .tulip import digest

GROUPS = HOME / "check-groups.npz"
METRICS = ("exact", "overlap", "left", "right")


def restore_titles():
    data = arrays()
    idx = np.flatnonzero(data["desc"][:, 5] == 1)
    _, chosen = select()
    reader = WordReader()
    labels = []
    for j, (text, item) in enumerate(contexts()):
        if j not in chosen or fold(chosen[j]) != 0:
            continue
        _, u = integrate(text, item, reader)
        if u is None:
            continue
        i = idx[len(labels)]
        a, b = data["ptr"][i : i + 2]
        check(np.array_equal(u[0], data["ids"][a:b]) and np.array_equal(u[1], data["desc"][i, :5]))
        labels.append(chosen[j])
    check(len(labels) == len(idx) == 1499 and len(set(labels)) == 976)
    return dict(idx=idx, title=group_ids(labels), crop=data["desc"][idx, 3])


def pool(title, values):
    groups = group_ids(title)
    out = np.zeros((groups.max() + 1, 1 + values.shape[1]))
    np.add.at(out, groups, np.column_stack([np.ones(len(values)), values]))
    return ordered(out)


def evaluate():
    f = HOME / "check.npz"
    check(digest(GROUPS) == read_rows("title_check")[0]["sha"])
    check(digest(f) == read_rows("adaptation")[0]["check"])
    data = arrays()
    with np.load(GROUPS) as d:
        title, crop, idx = (d[k] for k in ("title", "crop", "idx"))
    check(np.array_equal(idx, np.flatnonzero(data["desc"][:, 5] == 1)))
    steps = []
    scores = []
    ref = data["desc"][idx, 1:3]
    with np.load(f) as z:
        for record in read_rows("checks"):
            step = int(record["step"])
            x = z["step" + str(step)]
            raw = performance(x[:, 1:3], ref)
            check(np.array_equal(x[:, 0], idx) and np.array_equal(raw, x[:, 3:]))
            check(
                np.allclose(
                    raw.mean(0), [float(record[k]) for k in METRICS], atol=1.0e-13, rtol=0.0
                )
            )
            steps.append(step)
            scores.append(raw)
    check(
        len(steps) == 4 and steps[0] == 0 and steps[-1] == int(read_rows("adaptation")[0]["steps"])
    )
    totals = dict(steps=np.asarray(steps))
    score = np.stack(scores, axis=1)
    first = score[:, 0:1, 0]
    later = score[:, :, 0]
    paired = np.concatenate(
        [score, (later > first)[..., None], (later < first)[..., None]], axis=-1
    )
    for name, use in {"all": crop >= 0, "uncut": crop == 0, "cropped": crop > 0}.items():
        totals[name] = pool(title[use], paired[use].reshape(use.sum(), -1))
    return totals


def report(sums, draws=DRAWS):
    steps = sums["steps"]
    rows = []
    for name in ("all", "uncut", "cropped"):
        x = sums[name]
        count = x[:, 0]
        n = int(count.sum())
        y = x[:, 1:].reshape(len(x), len(steps), 6)
        check(
            (y >= 0).all()
            and (y <= count[:, None, None]).all()
            and np.array_equal(y[:, :, 0] - y[:, :1, 0], y[:, :, 4] - y[:, :, 5])
        )
        total = y.sum(0)
        rates = 100 * total / n
        boot = 100 * cluster_boot(y[:, :, :4], count, draws=draws)
        for i, k in enumerate(steps[1:], 1):
            for j, metric in enumerate(METRICS):
                rows.append(
                    dict(
                        group=name,
                        n=n,
                        titles=len(x),
                        step=k,
                        metric=metric,
                        initial=rates[0, j],
                        trained=rates[i, j],
                        gain=rates[i, j] - rates[0, j],
                        **ci(boot[:, i, j] - boot[:, 0, j], len(METRICS) * (len(steps) - 1)),
                        initial_exact=int(total[0, 0]),
                        trained_exact=int(total[i, 0]),
                        gained=int(total[i, 4]),
                        lost=int(total[i, 5]),
                        draws=draws,
                        seed=SEED,
                    )
                )
    return rows
