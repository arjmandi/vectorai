"""Matched controls at every word budget and explicit reference-only ceilings."""

import numpy as np

from .caraway_stats import DRAWS, SEED, aggregate, ci, cluster_boot, group_ids, ordered
from .guten import WIDTHS, check
from .jute import POLICIES
from .jute_grade import DIAGNOSTIC, ORACLES, one
from .lupine_grade import HEAD, RAW
from .oregano import ARMS
from .oregano_stats import POINTERS, comparison, rows
from .tarragon_stats import PANELS

CASES = tuple((a, k) for a in ARMS for k in POLICIES)
PATHS = DIAGNOSTIC + ORACLES
NAMES = POINTERS + tuple("jute_" + a + "_" + k for a, k in CASES)
MAIN = NAMES.index("jute_structured_list")
REF = NAMES.index("jute_direct_list")
LIMIT = len(HEAD) + len(NAMES) * len(RAW)


def apply(part, past, prior, z, outcomes, bounds, threshold=None):
    records = []
    decisions = []
    array = []
    multi = past["head"][:, 4].astype(bool)
    for j, (arm, kind) in enumerate(CASES):
        a = ARMS.index(arm)
        x = None if threshold is None else threshold[j]
        config, paths, action = one(z["scores"][:, a], z["key"][:, a], kind, outcomes[:, a], x)
        base = prior[:, POINTERS.index(arm + "_mode")]
        check(np.array_equal(base[:, [0, 2, 3, 4]], paths[:, 0]))
        check(np.all(paths[:, -1] <= bounds[:, a, 0]))
        keep = np.concatenate([paths, bounds[:, a]], axis=1)
        check(np.all(keep[:, :, 1:] <= keep[:, :, :1]))
        check(np.all(keep[:, :, 1:-1] <= keep[:, :, 2:]))
        decisions.append(action)
        records.append(dict(part=part, arm=arm, reward=kind, **config))
        array.append(keep)
    data = np.concatenate((prior, np.stack(decisions, axis=1)), axis=1)
    n = len(multi)
    extra = np.stack(array, axis=1)
    check(extra.shape == (n, len(CASES), len(PATHS), 4))
    m = extra & multi[:, None, None, None]
    y = np.column_stack([past["head"], data.reshape(n, -1), extra.reshape(n, -1), m.reshape(n, -1)])
    check(np.all(y >= 0) and np.all(y <= 1))
    outputs = dict(names=np.asarray(NAMES), paths=np.asarray(PATHS))
    flags = past["flags"]
    for k, j in zip(PANELS[part], (np.ones(n, bool), flags, ~flags), strict=False):
        q = aggregate(group_ids(past["groups"][j]), y[j])
        check(q.max() < 32768)
        outputs[k] = ordered(q.astype("i2"))
    return records, outputs


def report(part, data, draws=DRAWS):
    n = data[:, 0]
    v = data[:, len(HEAD) : LIMIT].reshape(len(n), len(NAMES), len(RAW))
    aux = data[:, LIMIT:].reshape(len(n), 2, len(CASES), len(PATHS), 4)
    check((aux[:, 1] <= aux[:, 0]).all() and (aux[:, 1] <= data[:, 4, None, None, None]).all())
    methods = comparison(False)[1]["combined"]
    compare = dict(
        unchanged=[POINTERS.index("structured_mode")],
        matched=[REF],
        equipped=[REF, REF + 1],
        historical=list(range(len(POINTERS))),
        direct=[*methods, REF, REF + 1],
        all_rivals=[i for i in range(len(NAMES)) if i != MAIN],
    )
    pairs = rows(part, n, NAMES, draws, v[:, :, 2:], {"primary": MAIN}, compare, "named")
    # Oracle comparisons describe availability, conditional on the original choices.
    # Neither a panel-optimal threshold nor a label-dependent ceiling is a prediction.
    totals = aux.sum(0)
    gains = []
    z = aux[:, :, :, 1:] - aux[:, :, :, :1]
    ix = []
    for j in range(len(CASES)):
        for p, step in enumerate(PATHS[1:]):
            if step == "global":
                continue
            for b in range(1 + len(WIDTHS)):
                ix.append((j, p, b))
    x = np.stack([z[:, 1, j, p, b] for j, p, b in ix], axis=1)
    sim = 100 * cluster_boot(x, n, draws=draws)
    for k, (j, p, b) in enumerate(ix):
        arm, kind = CASES[j]
        base = int(totals[1, j, 0, b])
        end = int(totals[1, j, p + 1, b])
        gains.append(
            dict(
                part=part,
                arm=arm,
                reward=kind,
                step=PATHS[p + 1],
                width=("all", *map(str, WIDTHS))[b],
                n=int(n.sum()),
                multi=int(data[:, 4].sum()),
                titles=len(n),
                original=base,
                found=end,
                delta=100 * (end - base) / int(n.sum()),
                **ci(sim[:, k], 4),
                draws=draws,
                seed=SEED,
            )
        )
    panel = []
    for j, (arm, kind) in enumerate(CASES):
        for h, scope in enumerate(("all", "required_lists")):
            for i, step in enumerate(PATHS):
                panel.append(
                    dict(
                        part=part,
                        arm=arm,
                        reward=kind,
                        subset=scope,
                        rule=step,
                        n=int(n.sum()),
                        multi=int(data[:, 4].sum()),
                        **dict(
                            zip(
                                ("literal", "screen48", "screen112", "screen224"),
                                map(int, totals[h, j, i]),
                                strict=True,
                            )
                        ),
                    )
                )
    return panel, pairs, gains
