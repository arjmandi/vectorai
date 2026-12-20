"""Only packet and public weights. Compare hashes against targets outside the worker."""

import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
from feed_wire import decode
from sign_reader import predict as interpret
from sign_reader import setup
from surface_public import context, embeddings


def predict(packet, questions, assets):
    return interpret(packet, questions, assets, decoder=decode)


def check(packet, questions, assets):
    if questions:
        raise ValueError("This worker only reconstructs states")
    m, _, p, _, _, _, public, _, transitions = assets
    start = clock()
    first, expanded, info = decode(packet, p, public, transitions)
    mid = clock()
    h = context(m, embeddings(m)[first])
    end = clock()
    if not np.isfinite(h).all():
        raise ValueError("Nonfinite states")
    return dict(
        expanded=hashlib.sha256(expanded).hexdigest(),
        state=hashlib.sha256(h.tobytes()).hexdigest(),
        words=hashlib.sha256(first.astype("<i4").tobytes()).hexdigest(),
        stats=json.dumps(info, sort_keys=True, allow_nan=False),
        decode_s=mid - start,
        lift_s=end - mid,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    import qa_reader

    qa_reader.setup = setup
    qa_reader.predict = check
    qa_reader.main()
