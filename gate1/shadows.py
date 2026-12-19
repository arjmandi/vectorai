"""Training-only versions of the fixed natural-book writers, for decoder calibration."""

import argparse

import mlx.core as mx
from fit import NETWORKS, complete
from lexical_data import TRAIN
from lexical_fit import fit_field, fit_network, panel
from lexical_static import METHODS, run
from modulated import KINDS


def fit(book):
    p, cap = panel(book)
    if not all(complete(p.name, cap, k) for k in METHODS):
        run(p, cap)
    for k in (*KINDS, *NETWORKS):
        if not complete(p.name, cap, k):
            if k in KINDS:
                fit_field(p, cap, k)
            else:
                fit_network(p, cap, k, None)
        mx.clear_cache()


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--books", choices=TRAIN, nargs="+", default=TRAIN)
    for b in q.parse_args().books:
        fit(b)
