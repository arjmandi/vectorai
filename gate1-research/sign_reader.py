"""One probability-coded sign packet and new questions. Only public assets."""

import hashlib
import json
import resource
from time import perf_counter as clock

import torch
from scope_bind import answers
from sign_packet import decode
from state_head import revise
from state_reader import setup as calibrated
from surface_public import context, embeddings, spans


def setup(root):
    assets = calibrated(root)
    torch.set_num_threads(1)
    return assets


def predict(packet, questions, assets, *, decoder=decode):
    m, tok, p, d, _, _, public, _, transitions = assets
    start = clock()
    first, expanded, info = decoder(packet, p, public, transitions)
    stop = clock()
    y = context(m, embeddings(m)[first])
    lift = clock()
    ids, repair = revise(y, m, p, d)
    proj = clock()
    locations = answers(tok, ids, questions)
    split = clock()
    qa = spans(m, tok, ids, questions)
    end = clock()
    return dict(
        y=y,
        ids=ids,
        first=first,
        positions=locations,
        model=qa,
        expanded=hashlib.sha256(expanded).hexdigest(),
        info=json.dumps(info, sort_keys=True, allow_nan=False),
        changed=repair["changed"],
        accepted=repair["accepted"],
        solve_s=lift - start,
        decode_s=stop - start,
        lift_s=lift - stop,
        lex_s=proj - lift,
        bind_s=split - proj,
        qa_s=end - split,
        read_s=end - start,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    import qa_reader

    qa_reader.setup = setup
    qa_reader.predict = predict
    qa_reader.main()
