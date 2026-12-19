"""Cross-fit only after all responses are sealed. Outcomes are released as anonymous counts."""

import sys
import time

import numpy as np

from src.scope_pair import (
    OUT,
    QUESTIONS,
    TIMES,
    assemble,
    check,
    lock,
    packed_docs,
    paths,
    save,
    stamp,
)
from src.scope_value import FUNCS, PRIMARY_TESTS, WEIGHTS, emit, rows
from src.scope_value_eval import (
    BOTH,
    CAP,
    SCORES,
    TASKS,
    capacity,
    decisions,
    joint,
    sum_sources,
    validate,
)
from src.scope_value_probe import (
    crossfit,
    folds,
    permutation,
    random_signs,
    refit_check,
    refit_matrix,
)

from .scope_value_read import matrix

FILE = OUT / "scope_value_clusters.npz"
PINS = (
    "SCOPE-VALUE-PLAN",
    "SCOPE-VALUE-RESPONSES",
    "SCOPE-VALUE-GRADE-CODE",
    "SCOPE-PAIR-PANELS",
    "SCOPE-PAIR-GRADE-CODE",
    "CONDA-SPLITS-CODE",
    "CONDA-SPLITS-MAPPED",
)


def partition():
    from src.conda_split import mapping
    from src.sumac_data import table

    from .conda_split_source import load
    from .scope_pair_grade import targets

    archive = load(0)
    sources, ledger = mapping(archive, [load(i) for i in range(1, 6)])
    check([k["passages"] for k in ledger] == [140] * 5)
    check(sources.tolist() == [int(r["fold"]) for r in table("conda_split_map")])
    selected, expected, pairs, details = assemble(archive)
    check(selected == packed_docs() and details["paired"] == QUESTIONS)
    with np.load(paths()[1], allow_pickle=False) as z:
        check(np.array_equal(z["pairs"], pairs))
    owner, y, category = targets()
    check(np.array_equal(owner, expected))
    group = sources[owner]
    _, site = np.unique(owner, return_inverse=True)
    stats = []
    for k, i, j in folds(site, group, (y >= 0).all(1)):
        stats.append(
            dict(
                fold=k,
                held=len(j),
                held_passages=len(np.unique(owner[j])),
                reversals=int((category[j] < 3).sum()),
                fitting=len(i),
                fitting_passages=len(np.unique(owner[i])),
                other_excluded=QUESTIONS - len(j) - len(i),
            )
        )
    check(sum(v["held_passages"] for v in stats) == 664)
    check(sum(v["held"] for v in stats) == QUESTIONS)
    check(sum(v["reversals"] for v in stats) == 1107)
    return site, group, y, category, stats


def features(bank, t, key):
    return np.concatenate([a[FUNCS.index(key), t] for a in bank], axis=2)


def evaluate(bank, t, site, fold, y, g, signs):
    results = {}
    null = {}
    checks = []
    for base in FUNCS:
        if base in WEIGHTS:
            continue
        keys = [base, *[k for k in FUNCS if WEIGHTS.get(k) == base]]
        views = [features(bank, t, k) for k in keys]
        ref = views[0]
        direct = crossfit(site, fold, y, ref, views, False)
        replica = crossfit(site, fold, y, ref, views, True)
        gap = float(np.max(abs(direct[2] - replica[2])))
        check(gap < 1e-8)
        for i, k in enumerate(keys):
            a = decisions(direct[0][i], direct[1][i], y, g, k == "exchange")
            b = decisions(replica[0][i], replica[1][i], y, g, k == "exchange")
            check(k not in results)
            results[k] = a
            errors = [float(np.max(abs(direct[j][i] - replica[j][i]))) for j in (0, 1)]
            changes = [int((a[j] != b[j]).sum()) for j in (2, 3, 4)]
            check(max(errors) < 1e-8 and not sum(changes), k, errors, changes)
            strict = int((np.sign(a[1]) != np.sign(b[1])).sum())
            check(np.array_equal(a[0][:, :3], b[0][:, :3]))
            check(np.array_equal(a[0][:, 4:6], b[0][:, 4:6]))
            meta = dict(
                strength=TIMES[t],
                method=k,
                probe=base,
                coef_max=gap,
                odd_max=errors[0],
                free_max=errors[1],
                odd_disagree=changes[0],
                single_disagree=changes[1],
                votes_disagree=changes[2],
                odd_strict_disagree=strict,
                influence_max=0.0,
                refit_max=0.0,
                refit_rows=0,
                scores=stamp(dict(odd=direct[0][i], single=direct[1][i])),
            )
            if k in PRIMARY_TESTS:
                mat = refit_matrix(site, fold, y, ref)
                independent = refit_matrix(site, fold, y, ref, True)
                dev = float(np.max(abs(mat - independent)))
                check(dev < 1e-8)
                delta = refit_check(mat, ref, site, fold, y, signs)
                p = permutation(mat, site, y, signs, a[1])
                q = permutation(independent, site, y, signs, b[1])
                for u, v in zip(p, q, strict=True):
                    check(np.array_equal(u, v), k)
                null[k] = np.stack(p, axis=-1)
                meta.update(influence_max=dev, refit_max=delta, refit_rows=17)
            checks.append(meta)
        print(TIMES[t], base, "replicated", len(keys), "methods", round(gap, 13), flush=True)
    check(set(results) == set(FUNCS))
    individual, world = joint(y, g, [results[k] for k in FUNCS])
    count, shared = sum_sources(site, g, individual, world)
    return count, shared, np.stack([null[k] for k in PRIMARY_TESTS]), checks


def run(act):
    check(act in ("export", "verify"))
    lock(*PINS)
    bank = matrix()
    site, fold, y, g, meta = partition()
    population, cap = capacity(site, g, y)
    signals = random_signs(len(population))
    tests = []
    score = []
    paired = []
    perm = []
    clock = []
    for t, value in enumerate(TIMES):
        start = time.perf_counter()
        counts, symmetric, random, checks = evaluate(bank, t, site, fold, y, g, signals)
        score.append(counts)
        paired.append(symmetric)
        perm.append(random)
        tests.extend(checks)
        clock.append(dict(strength=value, seconds=time.perf_counter() - start))
    results = dict(
        strategies=np.array(FUNCS),
        measures=np.array(SCORES),
        panels=np.array(TASKS),
        world_fields=np.array(BOTH),
        cap_fields=np.array(CAP),
        refit_names=np.array(PRIMARY_TESTS),
        strengths=np.array(TIMES),
        population=population,
        capacity=cap,
        score=np.stack(score),
        paired=np.stack(paired),
        null=np.stack(perm),
    )
    validate(results, True)
    save(FILE, results, act)
    emit("folds", meta, act)
    emit("crossfit", tests, act)
    emit("fit_" + act, clock, "export")
    print(act, len(tests), stamp(results), flush=True)


def report(act):
    from src.scope_value_report import report as statistics

    lock("SCOPE-VALUE-PLAN", "SCOPE-VALUE-PANELS", "SCOPE-VALUE-REPORT-CODE")
    if act != "export":
        lock("SCOPE-VALUE-RESULTS")
    with np.load(FILE, allow_pickle=False) as z:
        x = dict(z)
    validate(x, True)
    check(len(rows("crossfit")) == len(FUNCS) * len(TIMES))
    for k, v in statistics(x).items():
        emit(k, v, act)
        print(act, k, len(v), flush=True)


if __name__ == "__main__":
    stage, mode = sys.argv[1:]
    {"fit": run, "report": report}[stage](mode)
