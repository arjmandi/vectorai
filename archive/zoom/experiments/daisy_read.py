"""Run registered letter predictions in causal blocks, checking independence before release."""

import sys
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src.daisy import LABELS, rows
from src.daisy_read import CAP, EXPANSION, inventory, restore
from src.folio_run import device
from src.petal import check
from src.petal_compare import deviations
from src.petal_device import prepare, run
from src.petal_gather import measure
from src.petal_store import previous, record
from src.tulip_read import samples

from .daisy_pilot import write


def main(part):
    check(part in ("train", "dev", "test"))
    readings = []
    data, chunks = inventory(part)
    net, t = device()
    mx.set_cache_limit(160 * 1024**2)
    labels = prepare(net, LABELS)
    print("loaded", part, len(chunks), t, mx.__version__, flush=True)
    for i, c in enumerate(chunks):
        start = clock()
        evidence = c.inputs(mx.__version__)
        item = previous(c.output, evidence, c.shape)
        if item is None:
            v = rows(data, c.start, c.stop)
            io = clock() - start
            mx.reset_peak_memory()
            z, stats = measure(net, v, labels, CAP, EXPANSION)
            peak = mx.get_peak_memory()
            check(z.shape == c.shape and stats["largest"] <= EXPANSION and stats["peak"] <= CAP)
            loc = samples(np.asarray([len(x) for x in v]))
            native, ref = run(net, [v[j] for j in loc], labels, 1, "separate")
            err = deviations(native, z[loc])
            meta = dict(
                part=part,
                start=c.start,
                stop=c.stop,
                runtime=mx.__version__,
                load=t if i == 0 else 0,
                io=io,
                **stats,
                maximum=peak,
                checks=len(loc),
                extra=ref["logical"],
                verify=ref["elapsed"],
                **err,
            )
            item = record(c.output, evidence, meta, z)
        print(
            part,
            i + 1,
            c.stop,
            item["logical"],
            item["physical"],
            item["attention"],
            round(item["elapsed"], 3),
            round(clock() - start, 3),
            item["max_all"],
            item["changed"],
            flush=True,
        )
        c.verify(item)
        readings.append(item)
    d = restore(data, chunks, readings)
    write(part + "_read", readings)
    print("verified", part, len(d.lookup), len(d.values), len(chunks), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
