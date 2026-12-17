"""Replay each predefined policy on a sealed queue with labels unavailable to the reader."""

import sys
import time
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from src import aperture
from src.data import CACHE
from src.dividend import Context
from src.nearby import Streams, design
from src.pear import CONTROLS, FAMILIES, grid
from src.pear_budget import choose
from src.pear_read import Store, cached, estimate, serve
from src.pine_data import receipt
from src.queue_live import Search, answers, check_text
from src.quote_batch import Batch, Source
from src.rowan import check
from src.rowan_data import digest
from src.velocity_store import check_seals
from src.yew import HOME, METHODS, SPLITS
from src.yew_record import available

from .common import write
from .queue_live_run import models, select
from .yew_capture import inputs

BOX = CACHE / "pear"


def policies(stage):
    check(stage in (*SPLITS, "pilot"))
    rules = grid()
    ix = tuple(range(len(CONTROLS) + len(METHODS)))
    if stage == "tune":
        return tuple(range(len(rules)))
    if stage == "pilot":
        return ix + tuple(
            next(
                i
                for i, row in enumerate(rules)
                if row.kind == k and row.price == 1 and row.alpha == 2
            )
            for k in FAMILIES[:3]
        )
    check_seals("PEAR-CHOICE")
    selected = choose(receipt("pear_tune_scores"))
    check(selected == tuple(int(row["index"]) for row in receipt("pear_choice")))
    return ix + selected[:3]


def prepare(stage, state, pages):
    b = state.work.bank
    with np.load(HOME / stage / "input.npz") as f:
        term, gate = f["q"], f["g"]
    check(np.array_equal(term.astype("f2"), b.term) and np.array_equal(gate.astype("f2"), b.gate))
    page = aperture.Source(b.dp, b.token, state.span, None, np.empty(0))
    reader = SimpleNamespace(pages=pages, docs=page)
    ids = state.ids
    y = state.prior
    search = Search([], ids, y, b.query, state.ref)
    system = models(select())[1]
    words = Streams(b.word, b.qp, b.token, b.dp, ids).verify(y, state.span)
    rich = system["rich"].observe(y, words, state.features, design(y, state.bag))
    weak = system["weak"].observe(y, state.bag, state.features)
    context = Context.make(y, state.bag, state.features)
    bank = Source(b.query, b.word, b.qp, state.ref, b.doc, b.token, b.dp, term, gate)
    quote = cached(Batch(bank), ids, system)
    return reader, search, (rich, weak, context, quote, system)


def record(rule, layout, store, reader, search, context):
    pay, charge = store.buyer(layout)
    z = serve(rule.kind, pay, search.fields, context)
    count = store.audit(layout, pay, charge)
    a = check_text(reader, answers(reader, search, pay, z), search.ids)
    code = z.choice.code
    check(np.array_equal(a[:, 5], code // 2) and count.sum() == a[:, 3].sum())
    return dict(
        response=a,
        trace=pay.trace,
        mask=pay.mask,
        code=code,
        charge=charge,
        layouts=count,
        used=z.choice.act.mask,
    )


def run(stage):
    check_seals(
        "PEAR-PLAN",
        "PEAR-CORE",
        "PEAR-BUDGET",
        "PEAR-READ-CODE",
        "YEW-" + stage.upper(),
        "YEW-CORE",
    )
    start = time.monotonic()
    mx.set_cache_limit(192 * 1024**2)
    rules = grid()
    idx = policies(stage)
    check(len(set(idx)) == len(idx))
    BOX.mkdir(exist_ok=True, parents=True)
    file = BOX / (stage + ".npz")
    if file.exists() and stage != "pilot":
        raise FileExistsError(file)
    pages, questions = inputs(stage)
    state = available(stage, pages, questions)
    y, bits = estimate(state)
    plans = {i: rules[i].choose(y).reshape(state.ids.shape) for i in idx}
    print(stage, "locked", len(plans), time.monotonic() - start, flush=True)
    reader, search, context = prepare(stage, state, pages)
    archive = Store.load(stage, state, pages, y, bits)
    print(stage, "audited", time.monotonic() - start, flush=True)
    entries = []
    for t, i in enumerate(idx):
        result = record(rules[i], plans[i], archive, reader, search, context)
        if t == 0:
            samples = {}
        if rules[i].kind not in CONTROLS:
            identity = plans[i].tobytes()
            if identity in samples:
                check(all(np.array_equal(x, samples[identity][k]) for k, x in result.items()))
            else:
                samples[identity] = result
        entries.append(result)
        if t % 50 == 0:
            print(t, rules[i].tag, time.monotonic() - start, flush=True)
    # Check that repeated use of the same inputs did not change the response.
    for i in (0, 4, len(idx) - 1):
        a = record(rules[idx[i]], plans[idx[i]], archive, reader, search, context)
        check(all(np.array_equal(x, entries[i][k]) for k, x in a.items()))
    content = {k: np.stack([r[k] for r in entries]) for k in entries[0]}
    np.savez_compressed(file, indices=idx, **content)
    row = dict(
        stage=stage,
        n=len(questions),
        pairs=len(state.work.ask),
        policies=len(idx),
        unique_queue_layouts=len(samples),
        token_layers=int(content["charge"][:, :, 0].sum()),
        bytes=file.stat().st_size,
        sha256=digest(file),
    )
    print(row, flush=True)
    write("pear_" + stage + "_reads", [row])


if __name__ == "__main__":
    run(sys.argv[1])
