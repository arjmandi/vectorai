"""Bind every displayed reply to a causal forecast before reporting evaluation."""

from hashlib import sha256
from time import perf_counter

import numpy as np

from src.damage_policy import orders
from src.jury_choose import matrices, run
from src.vertex_study import verify

from .common import write
from .damage_inputs import records
from .jury_fit import data_for
from .jury_inputs import HOME, PANELS, indices


def panel_for(family):
    return "found" if family == "found" else "given"


def sequence(family):
    slots, _ = indices(panel_for(family))
    return np.array([[slots.index(k) for k in row] for row in orders(family)])


def observed(panel, data):
    validation = {
        (int(r["book"]), r["kind"]): r["digest"]
        for r in records("jury_folds")
        if r["panel"] == panel
    }
    with np.load(HOME / (panel + "-fit.npz")) as doc:
        ids = doc["ids"]
        if not np.array_equal(data["ids"], ids):
            raise ValueError("Check forecasts")
        for task in ("single", "pair", "change"):
            v = doc[task]
            for work in np.unique(ids // 100000):
                if sha256(v[ids // 100000 == work].tobytes()).hexdigest() != validation.pop(
                    (work, task)
                ):
                    raise ValueError("Forecast was modified")
        if validation:
            raise ValueError("Forecast missing")
        _, (i, j) = indices(panel)
        return matrices(data["empty"], doc["single"], i, j, data["aux"], doc["pair"], doc["change"])


def main():
    for name in ("JURY-FITTED", "JURY-CHOOSE-CODE"):
        verify(name + ".sha256")
    stats = []
    predictions = []
    for panel in PANELS:
        data = data_for(panel)
        raw = observed(panel, data)
        for family in [panel, "book"] if panel == "given" else [panel]:
            order = sequence(family)
            t = perf_counter()
            selection, detail = run(raw, data["known"], order)
            seconds = perf_counter() - t
            for method, x in selection.items():
                predictions.append(
                    dict(
                        family=family,
                        method=method,
                        requests=x.shape[0],
                        paths=x.shape[1],
                        steps=x.shape[2],
                        digest=sha256(x.tobytes()).hexdigest(),
                    )
                )
            np.savez(HOME / (family + "-choice.npz"), **selection)
            trace = {}
            for step, (preds, info, field) in detail.items():
                trace[str(step) + "_field"] = field
                for k, v in preds.items():
                    trace[str(step) + "_" + k] = v
                for name, row in info.items():
                    stats.append(
                        dict(
                            family=family,
                            prefix=step + 1,
                            method=name,
                            violation=row["violation"].max(),
                            residual=row["residual"].max(),
                            moved=np.mean(row["moved"] > 1e-8),
                            changed=row["changed"].mean(),
                            gap=row["gap"].max(),
                            bound=np.sqrt(2 * row["gap"].max()),
                        )
                    )
            np.savez(HOME / (family + "-trace.npz"), **trace)
            print(family, len(selection), seconds, flush=True)
    write("jury_project", stats)
    write("jury_choices", predictions)


if __name__ == "__main__":
    main()
