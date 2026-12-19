import numpy as np
from factor_lab import ROOT, clock, fc, heads, isolated, law, persist, write_factor
from first import bounds

from common import save_json, verify
from innovation_data import items
from innovation_run import cases, path
from interaction_gap import gains, linear_response
from machine import observations, words
from phase_score import observe, oracle


def run():
    head, word = heads()
    manifest = {r["input"]: r for r in cases()}
    data = {}
    with isolated("factor_code") as client:
        for doc in sorted(items(16), key=lambda d: d.order != "reordered"):
            if doc.order not in ["structured", "edit42", "reordered", "independent", "reworded"]:
                continue
            y = np.load(verify(path(doc.key), manifest[doc.key]["sha256"]))
            truth = observations.prepare(doc, word)
            for family in ["linear", "direct", "ode"]:
                key = doc.key + "-" + family
                dest = ROOT / "tmp" / "pilot" / key
                start = clock()
                wire, meta = write_factor(y, head, word, family)
                info = persist(dest, wire, meta, start)
                result = client.request(dest.read_bytes())
                stats, pred = observe(result, truth)
                g, ids, coef, _ = fc.read(wire)

                def project(x, g=g, ids=ids):
                    return g.expand(ids, g.analyze(x)[ids])

                info.update(
                    stats,
                    read_s=float(result["read_s"]),
                    after=bounds(g.expand(ids, coef), y, truth),
                    **gains(y, result["z"], project),
                )
                if doc.order == "reordered":
                    info["example"] = words.decode(result["slots"][[716]], word)[0]
                if family == "ode":
                    c = g.expand(ids, g.fit(y, ids, family))
                    info["before"] = bounds(c, y, truth)
                    info["unrounded"] = gains(y, law.endpoint(c, family), project)
                    info["slope"] = float(
                        2 * np.sum((y - project(y)) * linear_response(y, project))
                    )
                    ref = fc.solve(wire, reference=True)
                    info["reference_rel"] = float(
                        np.linalg.norm(ref - result["z"]) / np.linalg.norm(ref)
                    )
                    info["reference_strict"] = observe(oracle(ref, head, word), truth)[0]["strict"]
                data[key] = info
                save_json(ROOT / "pilot.json", data)
                print(
                    key,
                    info["layout"],
                    info["membership"],
                    info["bits"],
                    info["strict"],
                    info["facts"],
                    info["clauses"],
                    round(info["observed"], 2),
                    info["after"]["facts"],
                    info.get("example", ""),
                    flush=True,
                )


if __name__ == "__main__":
    run()
