"""Verify partial projections, then evaluate the locked menu against evidence."""

import numpy as np

from src.edge_data import digest
from src.last import CUTS
from src.neighbor import RISK, unique, unpack, validate
from src.neighbor_grade import compare, effects, evaluate, primary
from src.vertex_data import questions, titles
from src.vertex_study import verify

from .common import write
from .hop_eval import Evidence
from .neighbor_read import csv_rows, path, verify_menu
from .volume_data import full, gold


def read(policy):
    verify_menu("test")
    verify("NEIGHBORS-TEST.sha256", ("results/neighbor_test_records.csv",))
    records = csv_rows("test_records")
    if tuple(int(x["book"]) for x in records) != titles("test"):
        raise ValueError("Check test panel")
    width = np.zeros(max(int(x["groups"]) for x in records), np.int64)
    books, hops, traces = [], [], []
    profiles = [[] for _ in policy]
    for r in records:
        b = int(r["book"])
        fn = path("test", b)
        if (
            int(r["count"]) != len(policy)
            or r["sha256"] != digest(fn)
            or r["trained"] != digest(questions(b))
        ):
            raise ValueError("Wrong saved results")
        with np.load(fn, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
        ok, enough = validate(
            data["work"], data["orders"], data["truth"], data["raw"], policy, data["widths"]
        )
        np.testing.assert_array_equal(ok, data["valid"])
        np.testing.assert_array_equal(enough, data["enough"])
        w = data["widths"]
        if (
            w.shape != (int(r["n"]), int(r["groups"]))
            or np.any(w.sum(1) != int(r["edges"]))
            or data["last"].shape != (len(w), 3)
            or np.any(data["last"] > w.shape[1])
            or np.any(data["last"] < CUTS)
        ):
            raise ValueError("Different passages")
        width[: w.shape[1]] += w.sum(0, dtype=np.int64)
        meta = Evidence(full(b), gold(b))
        if meta.n != len(w) or len(meta.lengths) != w.shape[1]:
            raise ValueError("Incompatible annotations")
        for i in range(len(policy)):
            profiles[i].append(evaluate(data, meta, i))
        traces.append({name: data[name] for name in ("work", "valid", "last")})
        books.append(np.full(meta.n, b))
        hops.append(meta.hops)
    if sum(map(len, books)) != 1953:
        raise ValueError("Incorrect request count")
    panel = [
        [{k: np.concatenate([z[j][k] for z in samples]) for k in samples[0][j]} for j in range(3)]
        for samples in profiles
    ]
    table = {k: np.concatenate([item[k] for item in traces]) for k in traces[0]}
    return table, panel, np.concatenate(books), np.concatenate(hops), width


def summarize(books, hops, policy, selected, panel):
    data = []
    for q in selected:
        p = unpack(q)
        idx = policy.index(p)
        groups = [("all", np.ones(len(books), bool))]
        if q["version"] != "challenge":
            groups += [("four", hops == 4), ("drop37", books != 37)]
        if float(q["alpha"]) == RISK[0] and q["version"] == "fitted":
            groups += [(str(b), books == b) for b in np.unique(books)]
        for k, entries in zip(CUTS, panel[idx], strict=True):
            for subset, mask in groups:
                n = int(mask.sum())
                row = dict(
                    alpha=q["alpha"],
                    rule=p.rule,
                    version=q["version"],
                    k=k,
                    key=p.key,
                    subset=subset,
                    n=n,
                    joint_count=int(entries["joint"][mask].sum()),
                    enough_count=int(entries["joint_sufficient"][mask].sum()),
                    wins=int(entries["exact"][mask].sum()),
                    answers=int(entries["complete"][mask].sum()),
                    target=int(entries["full"][mask].sum()),
                )
                means = {name: v[mask].mean() for name, v in entries.items()}
                middle, tail, worst = np.quantile(entries["pairs"][mask], [0.5, 0.95, 1])
                data.append(dict(**row, **means, median=middle, p95=tail, largest=worst))
    return data


def main():
    selected = csv_rows("choices")
    policies = unique(selected)
    table, panel, books, hops, width = read(policies)
    results = summarize(books, hops, policies, selected, panel)
    matched = compare(table, policies, selected, width)
    active = primary(selected, policies)
    x, y, z = [panel[active[r]] for r in ("live", "band", "rank")]
    paired = [r for unit in ("title", "question") for r in effects(books, x, y, z, unit)]
    write("neighbor_outcomes", results)
    write("neighbor_frontier", matched)
    write("neighbor_paired", paired)
    for r in results:
        if float(r["alpha"]) == RISK[0] and r["version"] == "fitted" and r["subset"] == "all":
            print(
                *(
                    r[k]
                    for k in (
                        "key",
                        "k",
                        "joint_count",
                        "enough_count",
                        "wins",
                        "answers",
                        "target",
                    )
                ),
                round(r["pairs"], 2),
                round(r["distinct"], 2),
                flush=True,
            )
    for r in matched:
        if r["rule"] == "live" and r["alpha"] == RISK[0] and r["version"] == "fitted":
            print(r["metric"], r["k"], r["challenge"], round(r["gain"], 3), flush=True)
    print("verified", len(books), len(results), len(matched), len(paired), flush=True)


if __name__ == "__main__":
    main()
