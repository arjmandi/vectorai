"""Isolate the decoder. Only the grader sees supports or source variants."""

import json
from time import perf_counter as clock

import numpy as np
from modifier_fit import DEST, MENU, MODES
from polarity_grade import MODULES as POLARITY
from polarity_wire import marker
from public_worker import worker
from scope_sources import prepare
from scope_stage import contrast, evidence, examples
from surface_fit import ROOT, checked

from common import save_csv, save_json, verify

MODULES = (*POLARITY, "modifier_wire", "modifier_reader")


def evaluate(client, docs, info, case, tok, neg):
    i, v, c = case["i"], case["version"], case["cap"]
    raw = docs[i][v]
    if case["target"] != info[i]["uids"][v]:
        raise ValueError("Unexpected target")
    dest = DEST / f"{i}-{v}-{c}"
    gains = []
    samples = []
    first = {}
    for name in MENU:
        item = case["profiles"][name]
        plan = item["info"]
        for key in MODES:
            buf = verify(dest / f"{name}-{key}", item["files"][key]).read_bytes()
            if len(buf) != c:
                raise ValueError("Incorrect rate")
            out = client.ask(buf, [])
            if (
                int(out["conflicts"]) != plan["conflicts"]
                or int(out["unused"]) != plan["unused"]
                or out["tasks"].tolist() != plan["tasks"]
            ):
                raise ValueError("Decoder did not reconstruct schedule")
            y = out["ids"]
            result = evidence(raw, y, info[i], neg)
            if name == "base":
                first[key] = y
            before = first[key] == raw
            after = y == raw
            gains.append(
                dict(
                    i=i,
                    version=v,
                    cap=c,
                    kind=name,
                    method=key,
                    **result,
                    fixed=int((after & ~before).sum()),
                    spoiled=int((~after & before).sum()),
                    conflicts=plan["conflicts"],
                    unused=plan["unused"],
                    read_s=float(out["read_s"]),
                    solve_s=float(out["solve_s"]),
                    peak=int(out["peak"]),
                )
            )
            if not result["support"] or (key == "field" and i < 2):
                bad = np.flatnonzero(~after & before)
                error = []
                if len(bad):
                    j = int(bad[0])
                    error.append(
                        dict(
                            j=j,
                            expected=tok.decode([int(raw[j])]),
                            observed=tok.decode([int(y[j])]),
                        )
                    )
                samples.append(
                    dict(
                        i=i,
                        version=v,
                        cap=c,
                        kind=name,
                        method=key,
                        supports=examples(raw, y, tok, info[i]),
                        first_spoiled=error,
                    )
                )
    return gains, samples


def main():
    t0 = clock()
    cases = json.loads((ROOT / "modifier-fit.json").read_text())["cases"]
    tok = checked()
    docs, info = prepare(tok)
    neg = marker(tok)
    rows = []
    samples = []
    with worker(MODULES, "modifier_reader") as client:
        for j, r in enumerate(cases, 1):
            values, example = evaluate(client, docs["dev"], info["dev"], r, tok, neg)
            rows.extend(values)
            samples.extend(example)
            print(j, len(cases), round(clock() - t0, 1), flush=True)
    table, checks = contrast(rows, len(docs["dev"]), modes=MODES, kinds=tuple(MENU))
    for a in table:
        group = [r for r in rows if all(a[k] == r[k] for k in ("kind", "method", "cap"))]
        a.update(
            {
                k: sum(r[k] for r in group)
                for k in ("fixed", "spoiled", "conflicts", "unused", "solve_s")
            }
        )
    save_csv(ROOT / "modifier-stage.csv", rows)
    save_csv(ROOT / "modifier-summary.csv", table)
    save_csv(ROOT / "modifier-checks.csv", checks)
    save_json(ROOT / "modifier-examples.json", dict(samples=samples, elapsed_s=clock() - t0))


if __name__ == "__main__":
    main()
