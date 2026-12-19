"""Replay each inverse fit, remove rounding for an infeasible attribution control."""

import csv

import innovation
import numpy as np
import spectral as law
from common import OUTPUT, save_csv, verify
from innovation_data import path
from innovation_run import CAP, cases, location
from interaction_gap import energy, gains


def main():
    with (OUTPUT / "exception-outcomes.csv").open(newline="") as stream:
        index = {r["input"]: r for r in csv.DictReader(stream) if r["method"] == "local_ode"}
    rows = []
    for case in cases():
        key = case["input"]
        y = np.load(verify(path(key), case["sha256"]))
        info = index[key]
        packet = verify(location(key, "local_ode"), info["sha256"]).read_bytes()
        basis, rounded, family = innovation.read(packet)
        original = basis.fit(y, family)
        if innovation.encode(basis, original, family, CAP, 0) != packet:
            raise ValueError(f"Inverse did not reproduce bytes for {key}")
        state = law.endpoint(basis.expand(original), family)
        values = gains(y, state, basis.project)
        mse = float(info["error_sq"])
        rows.append(
            dict(
                input=key,
                index=case["index"],
                order=case["order"],
                rounded_error=mse,
                added_error=mse - values["observed"],
                rounding_energy=energy(original - rounded),
                **values,
            )
        )
        if case["order"] == "independent":
            print("replayed", case["index"], flush=True)
    save_csv(OUTPUT / "interaction-precision.csv", rows)


if __name__ == "__main__":
    main()
