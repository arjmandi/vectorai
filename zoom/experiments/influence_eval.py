"""Grade only sealed decisions. Independently count the fourth and final source."""

import numpy as np

from src.edge_data import digest
from src.influence_grade import LINKS, cases, diagnostics, grade
from src.reading_budget import log_wait
from src.role_eval import ceiling, compare, measures
from src.role_policy import CAPS
from src.vertex_data import titles
from src.vertex_study import verify

from .common import write
from .influence_panel import rows
from .influence_read import obtain
from .influence_test import choices, path
from .race_panel import display
from .role_eval import anchors
from .role_panel import get, labels


def read_all(options):
    verify("INFLUENCE-ORDERS.sha256", ("results/influence_decisions.csv",))
    ledger = rows("decisions")
    if tuple(int(x["book"]) for x in ledger) != titles("test"):
        raise ValueError("Check evaluated books")
    files = []
    for r in ledger:
        f = path(int(r["book"]))
        if digest(f) != r["sha256"]:
            raise ValueError("Decisions changed")
        files.append(np.load(f, allow_pickle=False))
    expected = {cfg.key + suffix for cfg in options for suffix in ("", "_single", "_nested")}
    if not all(set(t) == expected for t in files):
        raise ValueError("Verify panel")
    return files


def contrast(tab):
    archive = anchors()
    for name in LINKS:
        tab[(name, "primary")] = archive[name]
    spec = cases()
    panel = {}
    for (name, subset), v in tab.items():
        panel[name + "-" + subset] = v
    result = compare([(a + "-" + p, b + "-" + p, k) for a, b, p, k in spec], panel)
    for entry, (a, b, p, _k) in zip(result, spec, strict=True):
        entry.update(left=a, right=b, subset=p)
    return result


def compare_pairs(full, possible, pools):
    checks = []
    for name, x in full.items():
        for other in ("plain_0", "paid_64", "local_64", "one_64", "broken_64"):
            y = full[other]
            for pop in ("primary", "four"):
                use = pools[pop]
                both = use & x & y
                won = use & x & ~y
                lost = use & ~x & y
                missed = use & ~x & ~y & possible
                impossible = use & ~possible
                if (both | won | lost | missed | impossible).sum() != use.sum() or np.any(
                    (x | y) & ~possible
                ):
                    raise ArithmeticError("Infeasible success")
                checks.append(
                    dict(
                        method=name,
                        other=other,
                        subset=pop,
                        n=int(use.sum()),
                        possible=int((possible & use).sum()),
                        both=int(both.sum()),
                        won=int(won.sum()),
                        lost=int(lost.sum()),
                        missed=int(missed.sum()),
                        impossible=int(impossible.sum()),
                    )
                )
    return checks


def study(options, files, data, obs, meta):
    cost = data["words"]
    pools = meta.populations()
    outcomes = []
    info = []
    table = {}
    breakdown = []
    complete = {}
    for cfg in options:
        s = np.vstack([f[cfg.key] for f in files])
        if s.shape != cost.shape or not np.isfinite(s).all():
            raise ValueError("Unrecognized scores")
        reviewed = np.zeros_like(cost, bool)
        k = obs["k"][:, : cfg.depth]
        reviewed[np.arange(len(k))[:, None], k] = True
        tokens = obs["price"][:, : cfg.depth].sum(1)
        if reviewed.sum() != cfg.depth * len(k):
            raise ValueError("Repeated reviews")
        scores = diagnostics(s, meta.hits, reviewed)
        for pop in ("unique", "primary", "four"):
            summary, _ = measures(meta.title, pools[pop], scores)
            info.append(dict(method=cfg.key, subset=pop, **summary))
        priority = s - cfg.price * log_wait(cost, 1024)
        for mode in ("single", "nested"):
            key = cfg.key + "_" + mode
            mask = np.unpackbits(np.vstack([f[key] for f in files]), axis=-1).astype(bool)
            np.testing.assert_array_equal(mask, display(priority, cost, mode))
            criteria = grade(mask, cost, meta.hits, meta.count, mode)
            for i, cap in enumerate(CAPS[mode]):
                selected = {k: v[:, i] for k, v in criteria.items()}
                included = np.bitwise_count(
                    np.bitwise_or.reduce(meta.hits * mask[:, i] * ~reviewed, axis=1)
                )
                selected.update(tokens=tokens, from_unread=included / meta.count)
                if mode == "single":
                    complete[cfg.key] = selected["complete"]
                for pop in ("primary", "four", "one", "corrected", "all"):
                    use = pools[pop]
                    summary, by_work = measures(meta.title, use, selected)
                    outcomes.append(
                        dict(
                            method=cfg.key,
                            depth=cfg.depth,
                            mode=mode,
                            cap=cap,
                            subset=pop,
                            hits=int(selected["complete"][use].sum()),
                            **summary,
                        )
                    )
                    if mode == "single" and pop in ("primary", "four"):
                        table[(cfg.key, pop)] = by_work
                        breakdown.extend(dict(method=cfg.key, subset=pop, **r) for r in by_work)
    possible = ceiling(meta.hits, cost, meta.count, (1024,))[:, 0] == meta.count
    if (pools["four"] & possible).sum() != 250:
        raise ArithmeticError("Changed task feasibility")
    return dict(
        outcomes=outcomes,
        work=breakdown,
        forecasts=info,
        paired=contrast(table),
        changes=compare_pairs(complete, possible, pools),
    )


def check_plain(outcomes):
    verify("ROLES-RESULTS.sha256", ("results/role_test_outcomes.csv",))
    from .role_views import rows as history

    archive = {
        (r["mode"], int(r["cap"]), r["subset"]): r
        for r in history("test_outcomes")
        if r["method"] == "faces_relative"
    }
    for r in outcomes:
        if r["method"] == "plain_0":
            prior = archive[r["mode"], r["cap"], r["subset"]]
            for metric in ("n", "hits", "complete", "fraction", "words", "items"):
                if not np.isclose(float(prior[metric]), r[metric], atol=1e-12, rtol=0.0):
                    raise ValueError("Plain order changed")


def main():
    verify("INFLUENCE-GRADE.sha256")
    options = choices()
    files = read_all(options)
    data = get("test")
    obs = obtain("test", data)
    meta = labels(data, "test")
    try:
        table = study(options, files, data, obs, meta)
        check_plain(table["outcomes"])
    finally:
        for f in files:
            f.close()
    for k, v in table.items():
        write("influence_test_" + k, v)
        print(k, len(v), flush=True)


if __name__ == "__main__":
    main()
