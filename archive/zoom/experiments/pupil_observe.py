"""Read the public validation requests without labels after all display choices have been locked."""

import argparse

import mlx.core as mx

from src.edge_data import digest
from src.pupil_data import queries, weights, words
from src.pupil_law import MODES
from src.pupil_model import base
from src.pupil_optim import reload
from src.vertex_study import verify

from .common import write
from .pupil_fit import observe
from .pupil_select import frozen, ready


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=MODES)
    kind = parser.parse_args().kind
    verify("PUPIL-OBSERVE-CODE.sha256")
    for mode in MODES:
        frozen(mode)
        ready(mode)
    row = ready(kind)
    if row["model_hash"] != digest(weights(kind, 4)):
        raise ValueError("Check snapshot")
    data = queries("valid")
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(192 * 1024**2)
    w, frozen_table = base()
    trained = reload(weights(kind, 4), w, kind, 4)
    del w
    mx.eval(trained)
    record = observe("valid", kind, 4, trained, frozen_table, data, words(data))
    write("pupil_observed_" + kind, [dict(kind=kind, epoch=4, **record)])
    print("observed", kind, len(data), record["eval_tokens"], record["eval_seconds"], flush=True)


if __name__ == "__main__":
    main()
