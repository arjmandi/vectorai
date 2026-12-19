"""Test the derivative prediction before any new controlled run."""

import json

import numpy as np
from completion_code import METHODS, TEMPS, Map
from factor_lab import ROOT, fc, heads, law
from style import read_prior

from common import save_json, verify
from innovation_data import items
from innovation_run import path
from interaction_gap import gains
from machine import observations
from phase_score import observe, oracle


def main():
    public = read_prior()
    head, w = heads()
    rows = []
    for d in items(16):
        if d.order not in ("structured", "edit42", "reordered", "independent"):
            continue
        y = np.load(path(d.key))
        key = d.key + "-linear"
        file = ROOT / "tmp" / "pilot" / key
        meta = json.loads((ROOT / "pilot.json").read_text())[key]
        g, ids, theta, _ = fc.read(verify(file, meta["sha256"]).read_bytes())
        truth = observations.prepare(d, w)
        for stage, z in [
            ("ideal", g.expand(ids, g.analyze(y)[ids])),
            ("finite", law.A * g.expand(ids, theta)),
        ]:
            mapper = Map(g, ids, z, public)
            for temp in TEMPS:
                slope = 2 * float(np.sum((y - z) * mapper.field(z, temp)))
                for m in METHODS:
                    for depth, x in mapper.trace(m, temp):
                        amounts = gains(y, x, mapper.project)
                        if m in ("ode", "once", "iterate", "frozen_mass"):
                            np.testing.assert_allclose(mapper.project(x), z, atol=1.0e-9)
                        stat = observe(oracle(x, head, w), truth)[0]
                        rows.append(
                            dict(
                                stage=stage,
                                order=d.order,
                                temp=temp,
                                depth=depth,
                                method=m,
                                slope=slope,
                                strict=stat["strict"],
                                clauses=stat["clauses"],
                                **amounts,
                            )
                        )
            group = [r for r in rows if r["stage"] == stage and r["order"] == d.order]
            ode = min([r for r in group if r["method"] == "ode"], key=lambda r: r["observed"])
            direct = min(
                [r for r in group if r["method"] not in ("ode", "frozen_mass")],
                key=lambda r: r["observed"],
            )
            print(
                d.order,
                stage,
                "projection",
                round(ode["missed"], 3),
                "slope",
                round(ode["slope"], 2),
                "ode",
                ode["temp"],
                ode["depth"],
                round(ode["observed"], 2),
                ode["strict"],
                ode["clauses"],
                "best",
                direct["method"],
                round(direct["observed"], 2),
                direct["strict"],
                direct["clauses"],
                flush=True,
            )
            save_json(ROOT / "completion-pilot.json", rows)


if __name__ == "__main__":
    main()
