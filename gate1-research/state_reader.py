"""Paired reader intervention. Both projections see exactly the same lifted state."""

import resource
from time import perf_counter as clock

import numpy as np
import torch
from hop_reader import lift
from hop_reader import setup as calibrated
from scope_bind import answers
from state_head import revise
from surface_map import project
from surface_public import nearest, spans


def setup(root):
    a = calibrated(root)
    a[0].requires_grad_(False)
    u = torch.tensor(0.0, requires_grad=True)
    torch.autograd.grad(u**2, u)
    return a


def predict(packet, questions, assets):
    m, tok, p, d, *_ = assets
    start = clock()
    y, first, calls, _ = lift(packet, assets)
    mid = clock()
    # Do not supply first or the packet to either word decoder.
    u, _, _ = project(y, m, p, d)
    before = nearest(u, d)
    original = clock()
    after, stats = revise(y, m, p, d)
    revised = clock()

    def read(ids):
        return answers(tok, ids, questions), spans(m, tok, ids, questions)

    first_span, qa = read(before)
    t = clock()
    second_span, second_qa = read(after)
    end = clock()
    if np.array_equal(before, after) and not (
        np.array_equal(first_span, second_span) and np.array_equal(qa, second_qa)
    ):
        raise ValueError("Unstable QA")
    return dict(
        y=y,
        ids=before,
        positions=first_span,
        model=qa,
        after=after,
        second_span=second_span,
        second_qa=second_qa,
        calls=calls,
        first=first,
        changed=stats["changed"],
        accepted=stats["accepted"],
        before_sse=stats["attempt"]["initial_sse"],
        after_sse=stats["resulting_sse"],
        trials=stats["attempt"]["calls"],
        backward=stats["attempt"]["backward"],
        solve_s=mid - start,
        old_lex_s=original - mid,
        new_lex_s=revised - original,
        old_qa_s=t - revised,
        new_qa_s=end - t,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    import qa_reader

    qa_reader.setup = setup
    qa_reader.predict = predict
    qa_reader.main()
