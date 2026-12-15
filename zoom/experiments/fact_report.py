"""Grade sealed responses and keep numeric per-question data for paired comparisons."""

import sys
from array import array
from collections import defaultdict
from time import perf_counter

import numpy as np
import orjson

from src.data import RESULTS
from src.fact_history import Registry
from src.fact_labels import match_triples
from src.two_roles import source_key
from src.two_scoring import components, surface

from .common import write
from .fact_data import WORK
from .fact_evaluate import grading, scores
from .fact_history import REGISTRY
from .fact_roster import stream


def exposed():
    with np.load(WORK / "tokens-fit.npz") as f:
        ids = f["digests"]
        choose = np.unique(f["targets"][:, 0])
    return {h.decode("ascii") for h in ids[choose]}


def facts(raw, q, key, guide, exposure, history):
    table = surface(q)
    labels, miss, tied = match_triples(table, key, raw["evidences"])
    all_titles = {t for t, j in key}
    retained = sorted(all_titles & table.keys())
    previous = 0
    shown = 0
    for t in retained:
        lines = table[t]
        previous += int(source_key(t, lines) in exposure)
        compact = "".join("".join(lines).split())
        shown += int(compact in history.answers.get(t, {}))
    matched = {t for t, r in labels}
    observed = sum(bool(history.find(t, table[t], r)) for t, r in labels)
    attrs = dict(
        family=raw["type"],
        literal=int(guide.primary not in ("yes", "no")),
        titles=len(all_titles),
        later=int(any(j > 0 for t, j in key)),
        aligned=int(matched == all_titles),
        missed=miss,
        ambiguous=tied,
        exact_source=previous,
        seen=shown,
        known=observed,
        roles=len(labels),
        claims=len(raw["evidences"]),
        possible=int(all(t in table and 0 <= j < len(table[t]) for t, j in key)),
    )
    return labels, all_titles, attrs


def positions(labels, titles, value):
    _text, quotes, _shown, triples, _method, _bill = value
    if len(quotes) != len(triples):
        raise ValueError("Check relation and object counts")
    got = set()
    n = 0
    for (t, j, a, b, v), (_u, r, x) in zip(quotes, triples, strict=True):
        if x != v:
            raise ValueError("Check quoted value")
        if (j, a, b) in labels.get((t, r), ()):
            n += 1
            got.add(t)
    return dict(
        position=int(n == len(quotes) and got == titles),
        titles_found=len(got) / len(titles),
        objects_found=n,
    )


def groups(rows):
    x = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    yield "all", np.ones(len(rows), bool)
    for k in sorted(set(x["family"])):
        yield k, x["family"] == k
    for k, v in (
        ("two", x["titles"] == 2),
        ("four", x["titles"] == 4),
        ("first", x["later"] == 0),
        ("later", x["later"] == 1),
        ("more_facts", x["claims"] > x["titles"]),
        ("no_writer_source", x["exact_source"] == 0),
        ("all_writer_sources", x["exact_source"] == x["titles"]),
        ("some_writer_sources", (x["exact_source"] > 0) & (x["exact_source"] < x["titles"])),
        ("no_compatible_source", x["seen"] == 0),
        ("all_compatible_sources", x["seen"] == x["titles"]),
        ("unmatched", x["aligned"] == 0),
        ("matched", x["aligned"] == 1),
        ("no_reference_role", (x["known"] == 0) & (x["aligned"] == 1)),
        ("all_reference_roles", (x["known"] == x["roles"]) & (x["aligned"] == 1)),
        ("unsupported", x["possible"] == 0),
        ("yes_or_no", x["literal"] == 0),
        ("other", x["literal"] == 1),
    ):
        if v.any():
            yield k, v


def check_case_order(name, cases, labels):
    codes = components(labels)
    for r, k in zip(cases, codes, strict=True):
        r["component"] = k
    path = RESULTS / f"fact_{name}_cases.csv"
    # The first scoring pass materializes the groups. Further passes check content.
    if path.exists():
        import csv

        with path.open(newline="") as f:
            old = csv.DictReader(f)
            for record, r in zip(old, cases, strict=True):
                if record != {k: str(v) for k, v in r.items()}:
                    raise ValueError("Case grouping changed")
    else:
        write(f"fact_{name}_cases", cases)


def grade(name, kind):
    start = perf_counter()
    keys = exposed()
    history = Registry.load(REGISTRY)
    cases = []
    labels = []
    arrays = defaultdict(lambda: array("d"))
    order = None
    for (row, q, key, guide), (ident, predictions) in zip(
        grading(name), stream(name, kind), strict=True
    ):
        if q.qid != ident:
            raise ValueError("Questions in different order")
        if order is None:
            order = tuple(predictions)
        if tuple(predictions) != order:
            raise ValueError("Inconsistent choices")
        indexed = {}
        mapped = {}
        for policy, v in predictions.items():
            token = orjson.dumps(v)
            source = indexed.setdefault(token, policy)
            mapped[policy] = source
        vals = {k: predictions[k] for k in indexed.values()}
        batch = scores(row, q, key, guide, vals)
        aligned, titles, attrs = facts(row, q, key, guide, keys, history)
        labels.append(key)
        cases.append(attrs)
        for k, r in batch.items():
            r.update(positions(aligned, titles, vals[k]))
            r["bound"] = int(r["nested"] and r["joint_em"] and r["distinct_em"])
            r["arity"] = int(len(vals[k][3]) == attrs["claims"])
        if len(cases) == 1:
            columns = tuple(dict.fromkeys(k for r in batch.values() for k in r))
            names = frozenset(columns)
        if not all(r.keys() <= names for r in batch.values()):
            raise ValueError("Check metric names")
        for col in columns:
            arrays[col].extend(batch[mapped[m]].get(col, 0) for m in order)
        if len(cases) % 2000 == 0:
            print(name, kind, len(cases), round(perf_counter() - start, 3), flush=True)
    check_case_order(name, cases, labels)
    raw = {col: np.frombuffer(v, "d").reshape(len(cases), len(order)) for col, v in arrays.items()}
    if not all(np.isfinite(v).all() for v in raw.values()):
        raise ArithmeticError("Invalid scores")
    stats = []
    for group, mask in groups(cases):
        values = {k: v[mask].mean(axis=0) for k, v in raw.items()}
        for i, m in enumerate(order):
            stats.append(
                dict(
                    name=name,
                    method=m,
                    group=group,
                    n=int(mask.sum()),
                    **{k: float(v[i]) for k, v in values.items()},
                )
            )
            if group == "all" and not m.startswith("fixed_"):
                print(
                    name,
                    kind,
                    m,
                    *[
                        round(100 * values[u][i], 3)
                        for u in (
                            "position",
                            "title",
                            "sp_em",
                            "sp_f1",
                            "em",
                            "f1",
                            "evi_em",
                            "joint_em",
                            "nested",
                        )
                    ],
                    flush=True,
                )
    path = RESULTS / f"fact_{name}_{kind}_scores.npz"
    np.savez_compressed(path, methods=np.array(order), **raw)
    write(f"fact_{name}_{kind}", stats)
    print(name, kind, len(cases), round(perf_counter() - start, 3), flush=True)


if __name__ == "__main__":
    for job in sys.argv[2:]:
        grade(sys.argv[1], job)
