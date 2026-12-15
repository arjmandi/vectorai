"""Lock the plans selected by preliminary verification and add prespecified comparators."""

import argparse
import json

import numpy as np

from src.data import OUT

from .aperture_eval import HOME
from .clip_eval import available


def plan(tag):
    options = json.loads((OUT / f"clip_{tag}.json").read_text())
    jobs = {v["job"] for v in options.values()} - {"none"}
    jobs |= {
        "one96",
        "strong96",
        "strongpack96",
        "credible",
        "credible75",
        "equal96",
        "pack96",
        "drop160",
    }
    assert len(available("tune", tag)) == 23
    plan = {}
    for job in sorted(jobs):
        with np.load(HOME / f"probe_{tag}_tune_{job}.npz") as f:
            plan[job] = json.loads(f["params"].item())
    (OUT / f"clip_{tag}_jobs.json").write_text(json.dumps(plan, indent=2) + "\n")
    print("Selected runs", sorted(plan))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="main")
    plan(p.parse_args().tag)
