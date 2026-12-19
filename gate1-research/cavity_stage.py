"""Same paid observations, four profiles and two recurrence policies on five development sources."""

import hashlib
import json
from time import perf_counter as clock

from cavity_wire import MODES, PROFILES, tag
from modifier_fit import DEST
from modifier_grade import MODULES as CORE
from polarity_wire import marker
from public_worker import worker
from scope_sources import prepare
from scope_stage import contrast, evidence, examples
from surface_fit import ROOT, checked

from common import save_csv, save_json, verify

MODULES = (*CORE, "schedule_law", "cavity_law", "cavity_wire", "cavity_reader")
POLICIES = ("ordinary", "omit")
KINDS = tuple(f"{k}-{r}" for k in POLICIES for r in PROFILES)
CAP = 448


def main():
    t0 = clock()
    tok = checked()
    neg = marker(tok)
    data, meta = prepare(tok)
    cases = json.loads((ROOT / "modifier-fit.json").read_text())["cases"]
    rows = []
    samples = []
    with worker(MODULES, "cavity_reader") as c:
        for record in cases:
            if record["cap"] != CAP:
                continue
            i, v = record["i"], record["version"]
            raw = data["dev"][i][v]
            info = meta["dev"][i]
            if info["uids"][v] != record["target"]:
                raise ValueError("Incorrect version")
            sha = record["profiles"]["base"]["files"]["field"]
            path = DEST / f"{i}-{v}-{CAP}" / "base-field"
            base = verify(path, sha).read_bytes()
            for policy in POLICIES:
                for profile in PROFILES:
                    for method in MODES:
                        key = (policy, profile, method)
                        w = tag(base, key)
                        if len(w) != CAP or w[32:] != base[32:]:
                            raise ValueError("Unmatched allocation")
                        out = c.ask(w, [])
                        ids = out["ids"]
                        grade = evidence(raw, ids, info, neg)
                        kind = f"{policy}-{profile}"
                        stats = {
                            s: float(out[s]) for s in ("read_s", "solve_s", "sum_error", "minimum")
                        }
                        stats.update({s: int(out[s]) for s in ("peak", "edges", "calls")})
                        rows.append(
                            dict(
                                i=i,
                                version=v,
                                kind=kind,
                                method=method,
                                cap=CAP,
                                sha=hashlib.sha256(w).hexdigest(),
                                **grade,
                                **stats,
                            )
                        )
                        if not grade["support"] or (i < 2 and method == "field"):
                            samples.append(
                                dict(
                                    i=i,
                                    version=v,
                                    kind=kind,
                                    method=method,
                                    supports=examples(raw, ids, tok, info),
                                )
                            )
            print(i, v, len(rows), 20 * len(KINDS) * len(MODES), round(clock() - t0, 1), flush=True)
    table, checks = contrast(rows, len(data["dev"]), modes=tuple(MODES), kinds=KINDS, rates=(CAP,))
    for rec in table:
        group = [r for r in rows if r["kind"] == rec["kind"] and r["method"] == rec["method"]]
        for k in ("edges", "calls", "solve_s"):
            rec[k] = sum(r[k] for r in group)
    save_csv(ROOT / "cavity-stage.csv", rows)
    save_csv(ROOT / "cavity-summary.csv", table)
    save_csv(ROOT / "cavity-checks.csv", checks)
    save_json(ROOT / "cavity-examples.json", dict(samples=samples, elapsed_s=clock() - t0))


if __name__ == "__main__":
    main()
