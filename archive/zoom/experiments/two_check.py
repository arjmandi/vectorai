"""Reproduce the live hashes using individual partial loads, including direct routes."""

import sys
import zlib
from itertools import batched

import numpy as np
import orjson

from src.two_scoring import digest
from src.twowiki import HOME

from .common import write
from .two_config import TIMED, arms
from .two_live import BATCH, population, reset, serve
from .two_load import load


def audit(release):
    roster = population(release)
    order = orjson.loads(zlib.decompress((HOME / f"live-positions-{release}.zlib").read_bytes()))
    if not [i for i, _ in roster] == order:
        raise ValueError("Check replay order")
    config = arms(release)
    with np.load(HOME / f"predicted-{release}.npz") as f:
        for name in TIMED:
            rule = config[name]
            reset()
            model, cost = load(
                release, route=rule.route, policy=rule.policy, mode=rule.mode, history=rule.history
            )
            expected = f[name][order]
            result = []
            for group in batched(roster, BATCH):
                _, observed = serve(model, group, rule)
                result.extend(digest(got) for got, _ in observed)
            if not np.array_equal(expected, result):
                raise ValueError("Changed outputs for " + name)
            row = dict(
                edition=release,
                method=name,
                requests=len(expected),
                status="matched",
                weights=cost["bytes"],
            )
            yield row
            print(release, name, len(expected), flush=True)


if __name__ == "__main__":
    for version in sys.argv[1:]:
        write(f"twowiki_recheck_{version}", list(audit(version)))
