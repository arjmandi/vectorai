"""One isolated read for each paid writer-selected method and independent source version."""

import json
from time import perf_counter as clock

from modifier_grade import MODULES
from modifier_select import CAP, DEST, MENU, MODES
from polarity_wire import marker
from public_worker import worker
from scope_sources import prepare
from scope_stage import contrast, evidence, examples
from surface_fit import ROOT, checked

from common import save_csv, save_json, verify


def main():
    before = clock()
    tok = checked()
    neg = marker(tok)
    docs, meta = prepare(tok)
    cases = json.loads((ROOT / "modifier-select.json").read_text())["cases"]
    rows = []
    samples = []
    with worker(MODULES, "modifier_reader") as client:
        for j, r in enumerate(cases, 1):
            i, v, cap = r["i"], r["version"], r["cap"]
            info = meta["dev"][i]
            raw = docs["dev"][i][v]
            if r["target"] != info["uids"][v] or cap != CAP:
                raise ValueError("Unexpected target")
            for key in MODES:
                best = r["winners"][key]
                trials = r["scans"][key]

                def score(a, trials=trials):
                    return trials[a]["classes"], trials[a]["all"]

                a = min(range(len(MENU)), key=score)
                if MENU[a] != best["bits"]:
                    raise ValueError("Writer choice changed")
                path = DEST / f"{i}-{v}-{cap}" / key
                buf = verify(path, best["digest"]).read_bytes()
                if len(buf) != cap:
                    raise ValueError("Wrong length")
                out = client.ask(buf, [])
                plan = r["options"][a]
                if (
                    int(out["unused"]) != plan["unused"]
                    or int(out["conflicts"]) != plan["conflicts"]
                ):
                    raise ValueError("Decoder did not reconstruct schedule")
                y = out["ids"]
                grade = evidence(raw, y, info, neg)
                rows.append(
                    dict(
                        i=i,
                        version=v,
                        cap=cap,
                        kind="selected",
                        method=key,
                        **grade,
                        **plan,
                        read_s=float(out["read_s"]),
                        solve_s=float(out["solve_s"]),
                        peak=int(out["peak"]),
                        write_s=r["init_s"]
                        + sum(r["shared_s"])
                        + sum(t["seconds"] for t in trials),
                    )
                )
                if not grade["support"] or (key == "field" and i < 2):
                    samples.append(
                        dict(
                            i=i,
                            version=v,
                            method=key,
                            bits=MENU[a],
                            supports=examples(raw, y, tok, info),
                        )
                    )
            print(j, len(cases), round(clock() - before, 1), flush=True)
    table, checks = contrast(rows, len(docs["dev"]), modes=MODES, kinds=("selected",), rates=(CAP,))
    for r in table:
        group = [t for t in rows if t["method"] == r["method"]]
        for k in ("bits", "unused", "solve_s", "write_s", "conflicts"):
            r[k] = sum(t[k] for t in group)
        for k in MENU:
            r[f"chosen_{k}"] = sum(t["bits"] == k for t in group)
    save_csv(ROOT / "modifier-selected-stage.csv", rows)
    save_csv(ROOT / "modifier-selected-summary.csv", table)
    save_csv(ROOT / "modifier-selected-checks.csv", checks)
    save_json(
        ROOT / "modifier-selected-examples.json", dict(samples=samples, elapsed_s=clock() - before)
    )


if __name__ == "__main__":
    main()
