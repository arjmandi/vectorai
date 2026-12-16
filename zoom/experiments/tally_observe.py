"""Run chosen model snapshots on public inputs without asking for the answers."""

import mlx.core as mx

from src.edge_data import digest
from src.tally_io import reload, weights
from src.tally_model import base
from src.vertex_study import verify

from .common import write
from .tally_fit import observe
from .tally_inputs import inputs
from .tally_select import checks, data_for, frozen, model_ids


def main():
    checks()
    verify("TALLY-OBSERVE-CODE.sha256")
    selected = frozen()
    epochs = sorted({d.epoch for d in selected.values()})
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(320 * 1024**2)
    data = data_for("valid")
    x = inputs(data, True)
    train = model_ids()
    w, frozen_table = base()
    records = []
    for epoch in epochs:
        if digest(weights(epoch)) != train[epoch]:
            raise ValueError("Check chosen snapshot")
        snap = reload(weights(epoch), w)
        row = observe("valid", epoch, snap, frozen_table, data, x)
        row.update(
            epoch=epoch,
            windows=sum(len(a.pieces) for a in x),
            multi=sum(len(a.pieces) > 1 for a in x),
            tokens=sum(sum(map(len, a.pieces)) for a in x),
        )
        records.append(row)
        print(epoch, row["words"], row["eval_seconds"], row["model_hash"], flush=True)
        del snap
        mx.clear_cache()
    write("tally_observed", records)


if __name__ == "__main__":
    main()
