"""Verify the frozen displays and term predictions before reading any test labels."""

import numpy as np

from src.edge_data import digest
from src.influence_grade import grade
from src.role_eval import ceiling, compare, measures
from src.role_policy import CAPS
from src.subjects import LIMIT, lexicon
from src.subjects_policy import BASES, SEEDS, comparisons, order
from src.vertex_data import titles
from src.vertex_study import verify

from .common import write
from .hop_data import FILES, HOME
from .influence_panel import rows as original
from .role_eval import anchors
from .role_panel import get, labels
from .subjects_fit import parse, rows
from .subjects_test import chosen, path
from .volume_data import full


def decisions(plans):
    verify(
        "SUBJECTS-ORDERS.sha256",
        ("results/subjects_decisions.csv", "results/subjects_test_filter.csv"),
    )
    record = rows("decisions")
    if tuple(int(k["book"]) for k in record) != titles("test"):
        raise ValueError("Check evaluated titles")
    groups = []
    for k in record:
        b, n = int(k["book"]), int(k["n"])
        file = path(b)
        if digest(file) != k["sha256"]:
            raise ValueError("Changed final decisions")
        with np.load(file, allow_pickle=False) as t:
            out = dict(t)
        if (
            out["top"].shape != (4, len(plans), n, 5)
            or out["single"].shape != (4, len(plans), n, 64)
            or out["nested"].shape != (len(plans), n, 4, 64)
            or out["top"].max() >= LIMIT
            or out["top"].min() < -1
        ):
            raise ValueError("Incorrect decision archive")
        groups.append(out)
    return {
        k: np.concatenate([g[k] for g in groups], axis=1 if k == "nested" else 2)
        for k in ("top", "single", "nested")
    }


def truth():
    import pyarrow.parquet as pq

    verify("SUBJECTS-ORDERS.sha256")
    target = {t for b in titles("test") for t in full(b)["questions"]}
    found = {}
    for name in sorted(FILES):
        if not name.endswith(".parquet"):
            continue
        file = HOME / name
        if digest(file) != FILES[name]["sha256"]:
            raise ValueError("Changed annotation")
        for r in pq.read_table(file, columns=["question", "keywords"]).to_pylist():
            q = r["question"]
            if q in target:
                if q in found:
                    raise ValueError("Nonunique question")
                found[q] = parse(r["keywords"])
    if set(found) != target:
        raise ValueError("Missing keyword")
    ref = []
    for b in titles("test"):
        x = full(b)
        term = lexicon(x["docs"])[0]
        if len(term) != LIMIT:
            raise ValueError("Check vocabulary")
        address = {t: i for i, t in enumerate(term)}
        ref.extend(address.get(found[q], -2) for q in x["questions"])
    return np.array(ref)


def diagnostic(data, meta, y, plans, archive):
    pools = meta.populations()
    out = []
    for j, seed in enumerate(SEEDS):
        r = np.concatenate(
            [np.argsort(order(seed, b, int((data["title"] == b).sum()))) for b in titles("test")]
        )
        masks = {k: pools[k] for k in ("primary", "four", "one", "all")}
        masks.update(early=(r < 10) & pools["primary"], late=(r >= 40) & pools["primary"])
        for i, p in enumerate(plans):
            if p.method in BASES:
                continue
            top = archive["top"][j, i]
            if np.any(top < 0) or not np.all(np.diff(np.sort(top, axis=1), axis=1) > 0):
                raise ValueError("Incorrect top subjects")
            hit = top == y[:, None]
            scores = dict(available=y >= 0, top1=hit[:, 0], top5=hit.any(1))
            for name, keep in masks.items():
                values, _ = measures(meta.title, keep, scores)
                out.append(dict(method=p.key, seed=seed, subset=name, **values))
    return out


def checks(outcomes):
    verify("INFLUENCE-RESULTS.sha256", ("results/influence_test_outcomes.csv",))
    earlier = {
        (r["method"], r["mode"], int(r["cap"]), r["subset"]): r for r in original("test_outcomes")
    }
    for r in outcomes:
        if not r["method"].startswith("original_"):
            continue
        key = "local_" + str(r["depth"]) if r["depth"] else "plain_0"
        prev = earlier[key, r["mode"], r["cap"], r["subset"]]
        for k in ("n", "hits", "complete", "fraction", "words", "items"):
            if not np.isclose(float(prev[k]), r[k], atol=1.0e-12, rtol=0.0):
                raise ArithmeticError("Prior control changed")


def study(data, meta, plans, archive):
    cost = data["words"]
    pools = meta.populations()
    possible = ceiling(meta.hits, cost, meta.count, (1024,))[:, 0] == meta.count
    complete = {}
    outcomes = []
    breakdown = []
    changes = []
    paired = {}
    for i, p in enumerate(plans):
        for j, seed in enumerate(SEEDS):
            for mode in ("single", "nested") if seed == 0 else ("single",):
                packed = archive[mode][i] if mode == "nested" else archive[mode][j, i, :, None, :]
                mask = np.unpackbits(packed, axis=-1).astype(bool)
                score = grade(mask, cost, meta.hits, meta.count, mode)
                for k, cap in enumerate(CAPS[mode]):
                    receipt = {q: v[:, k] for q, v in score.items()}
                    primary = seed == 0 and mode == "single"
                    if primary:
                        complete[p.key] = receipt["complete"]
                        if (complete[p.key] & ~possible).any():
                            raise ArithmeticError("Impossible success")
                    for name in ("primary", "four", "one", "corrected", "all"):
                        use = pools[name]
                        means, part = measures(meta.title, use, receipt)
                        outcomes.append(
                            dict(
                                method=p.key,
                                depth=p.depth,
                                mode=mode,
                                cap=cap,
                                subset=name,
                                seed=seed,
                                hits=int(receipt["complete"][use].sum()),
                                **means,
                            )
                        )
                        if primary and name in ("primary", "four"):
                            breakdown.extend(dict(method=p.key, subset=name, **r) for r in part)
                            if name == "primary":
                                paired[p.key] = part
    paired["fixed96"] = anchors()["fixed96"]
    for d in (0, 24, 64):
        key = "set_" + str(d)
        x = complete[key]
        for p in plans:
            if p.depth != d:
                continue
            y = complete[p.key]
            for name in ("primary", "four", "one"):
                use = pools[name]
                changes.append(
                    dict(
                        method=key,
                        other=p.key,
                        subset=name,
                        n=int(use.sum()),
                        possible=int((possible & use).sum()),
                        won=int((use & x & ~y).sum()),
                        lost=int((use & y & ~x).sum()),
                        both=int((use & x & y).sum()),
                        missed=int((use & possible & ~x & ~y).sum()),
                    )
                )
    checks(outcomes)
    return dict(
        outcomes=outcomes, work=breakdown, changes=changes, paired=compare(comparisons(), paired)
    )


def main():
    for k in ("SUBJECTS-SELECTION", "SUBJECTS-OBSERVE", "SUBJECTS-FINAL", "SUBJECTS-GRADE"):
        verify(k + ".sha256")
    plans = chosen()
    archive = decisions(plans)
    data = get("test")
    meta = labels(data, "test")
    panel = study(data, meta, plans, archive)
    panel["terms"] = diagnostic(data, meta, truth(), plans, archive)
    for name, t in panel.items():
        write("subjects_test_" + name, t)
        print(name, len(t), flush=True)


if __name__ == "__main__":
    main()
