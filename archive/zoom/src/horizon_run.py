"""Give each isolated reader a service budget and withhold the questions from all writers."""

from time import perf_counter

import mlx.core as mx
import numpy as np

from .bary_run import one, prepare, reply
from .folio_build import timed
from .folio_handles import commit, trial
from .horizon_menu import ALIASES, OPTIONS, SEED, Written, roster
from .horizon_store import label
from .horizon_support import audit
from .match_local import observe
from .match_run import drift
from .spine_calls import cold_trial
from .velocity_live import answer, tile
from .velocity_trace import arrays, trajectory
from .velocity_window import LIVE, Service, rebuild


def reader_models(gates, data):
    return {s.name: (s, gates[s.method], rebuild(data, s)) for s in LIVE}


class Dispatch:
    """The offline tail inventory is common across articles. Accounts are not."""

    def __init__(self, n, models):
        if n < 1 or list(models) != [z.name for z in LIVE]:
            raise ValueError("Check number of questions and readers")
        self.models = models
        self.n = n
        self.serving = {}

    def __call__(self, net, frame, native, name, tail):
        if name == "tile":
            z = tile(net, frame.banks, tail)
            mx.eval(z)
            return np.asarray(z).astype(float)
        if name not in ALIASES:
            return one(net, frame, native, name, tail)
        if name not in self.serving:
            self.serving[name] = Service(*self.models[name], self.n)
        return answer(net, frame.banks, tail, self.serving[name])

    def report(self):
        if set(self.serving) != set(self.models):
            raise ArithmeticError("Missing live reader")
        return {k: v.check() for k, v in self.serving.items()}


def identify(ref, short):
    code = label(ref, short)
    if code == "interface":
        return SEED - 2
    if code == "trial":
        return SEED - 1
    return SEED + ref.article


def run(net, ref, models, *, short=False, show=True, opening=0.0, launch=0.0):
    seed = identify(ref, short)
    count = 96 if short else 512
    menu = roster(short)
    start = perf_counter()
    mx.clear_cache()
    mx.reset_peak_memory()
    doc = trial(ref) if short else ref.open()
    if show:
        print("writing", ref.split, ref.article, len(doc.prefix), flush=True)
    (frames, native, meta), setup = timed(prepare, net, doc, menu, count, OPTIONS, Written)
    identity = commit(meta)
    writer_peak = mx.get_peak_memory()
    if show:
        print("committed", ref.article, identity, round(setup, 3), writer_peak, flush=True)
    # First access to any readers' requests or to their number.
    req = ref.requests()
    if req["free"] != doc.prefix[:8]:
        raise ArithmeticError("Unexpected header")
    tails = [v[:48] for v in req["tails"][:2]] if short else req["tails"]
    choose = Dispatch(len(tails), models)
    calls, serve = timed(reply, net, frames, native, tails, seed, show, choose)
    ready_peak = mx.get_peak_memory()
    debit = choose.report()
    max_gap, differences = drift(calls, "full", "native")
    if show:
        print("served", ref.article, len(tails), round(serve, 3), max_gap, differences, flush=True)
    # The following collect observations for inference diagnostics. No method is timed here again.
    fixed = {k: f for k, f in frames.items() if k not in ALIASES}
    trace, diag = timed(observe, net, fixed, tails[0])
    (support, nested), inspection = timed(audit, fixed, ref.article)
    observed, recording = timed(
        lambda banks: arrays([trajectory(net, banks, t) for t in tails]), frames["full"].banks
    )
    del fixed, frames, native
    cold = cold_trial(net, doc, tails[0], OPTIONS["chunk"], calls)
    return dict(
        split=ref.split,
        article=ref.article,
        seed=seed,
        short=short,
        n=len(tails),
        prefix=len(doc.prefix),
        repeat=len(doc.repeat),
        ask=sum(map(len, tails)),
        suffix=commit(tails),
        writer=meta,
        commit=identity,
        calls=calls,
        debit=debit,
        trace=trace,
        audit=support,
        nested=nested,
        setup=setup,
        serve=serve,
        diagnostic=diag,
        inspection=inspection,
        recording=recording,
        peak_write=writer_peak,
        peak_read=ready_peak,
        peak_total=mx.get_peak_memory(),
        max_drift=max_gap,
        disagreements=differences,
        seconds=perf_counter() - start,
        opening=opening,
        launch=launch,
        **cold,
    ), observed
