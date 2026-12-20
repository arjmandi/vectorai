"""Only packet and prompts enter. The original matrix and derivative are never retained."""

import resource
from time import perf_counter as clock

import numpy as np
import torch
from cavity_wire import predict as conditional
from hop_reader import lift as baseline
from hop_reader import setup as calibrated
from scope_bind import answers
from sketch_flow import Observation
from sketch_geometry import direct
from sketch_wire import MAGIC, parse
from surface_map import project
from surface_public import context, embeddings, nearest, spans
from text_constraint import best_path


def setup(root):
    assets = calibrated(root)
    assets[0].requires_grad_(False)
    u = torch.tensor(0.0, requires_grad=True)
    torch.autograd.grad(u**2, u)
    return assets


def lift(buf, assets):
    m, _, p, _, _, _, public, _, transitions = assets
    if buf[:4] != MAGIC:
        x, ids, calls, ok = baseline(buf, assets)
        return x, ids, calls, ok, 0
    pkt, b, s, _, key = parse(buf, p)
    second = conditional(("omit", "full", "single"), pkt, p, public)[0]
    flow = Observation(
        m, p, pkt, public, b, s, proposal=second if key.startswith("clash_") else None
    )
    rule = key.removeprefix("clash_")
    if rule == "rescore":
        q = direct(second, flow.axes, b, s)
        calls = 0
    else:
        q, metadata = flow.solve(rule)
        calls = metadata["calls"]
    groups = flow.rows.numpy()
    pos, ok = best_path(q, groups, transitions)
    ids = groups[np.arange(len(pos)), pos]
    y = context(m, embeddings(m)[ids])
    return y, ids, calls + 1, int(ok), calls


def respond(buf, questions, assets):
    m, tok, p, d, *_ = assets
    t = clock()
    x, first, calls, ok, reverse = lift(buf, assets)
    s = clock()
    u, _, _ = project(x, m, p, d)
    ids = nearest(u, d)
    label = clock()
    assigned = answers(tok, ids, questions)
    split = clock()
    qa = spans(m, tok, ids, questions)
    end = clock()
    return dict(
        y=x,
        ids=ids,
        first=first,
        calls=calls,
        unused=0,
        feasible=ok,
        backward=reverse,
        positions=assigned,
        model=qa,
        read_s=end - t,
        solve_s=s - t,
        lex_s=label - s,
        bind_s=split - label,
        qa_s=end - split,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_mlx=0,
    )


def main():
    import qa_reader

    qa_reader.setup = setup
    qa_reader.predict = respond
    qa_reader.main()
