"""Make one isolated document memory, then and only then open the fresh suffixes."""

import csv
from time import perf_counter

import mlx.core as mx
import numpy as np

from .folio_build import construct, timed
from .folio_call import answer
from .folio_data import BASE, FOLDER, ROOT, digest, pack
from .folio_handles import commit, trial
from .folio_local import evidence
from .folio_reader import letter_logits, tokens


def read_receipts(labels):
    for name in labels:
        lines = (ROOT / ("FOLIO-" + name + ".sha256")).read_text().splitlines()
        if not lines:
            raise ValueError("Empty file list")
        for line in lines:
            before, path = line.split()
            if digest((ROOT / path).read_bytes()) != before:
                raise ArithmeticError("Unexpected change at " + path)


def device():
    from mlx_lm import load

    from experiments.generate import check

    check()
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(256 * 1024**2)
    mx.random.seed(398970)
    start = perf_counter()
    net, _ = load(str(FOLDER))
    a = net.args
    if (
        len(net.layers),
        a.head_dim,
        a.num_attention_heads,
        a.num_key_value_heads,
        a.tie_word_embeddings,
    ) != (36, 128, 32, 8, True):
        raise ValueError("Unexpected model")
    mx.eval(net.parameters())
    mx.synchronize()
    return net, perf_counter() - start


def table(name, rows):
    if not rows:
        raise ValueError("No rows to write")
    with (ROOT / "results" / ("folio_" + name + ".csv")).open("w") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def persist(study, article, item):
    store = BASE / "runs" / study
    store.mkdir(exist_ok=True, parents=True)
    name = store / f"{article:03d}.json"
    raw = pack(item)
    if name.exists() and name.read_bytes() != raw:
        raise FileExistsError("Use a fresh run identifier")
    name.write_bytes(raw)
    if digest(name.read_bytes()) != digest(raw):
        raise ArithmeticError("Failed to save run")
    return digest(raw)


def retained(net, doc, samples, recipes, chunk, tile):
    memories, native, meta, cost = construct(net, doc, samples, recipes, chunk=chunk, tile=tile)
    refs = dict(
        prefix=commit(doc.prefix),
        repeat=commit(doc.repeat),
        probes=samples,
        chunk=chunk,
        tile=tile,
        methods=meta,
        charges=cost,
    )
    return memories, native, refs


def run(
    net, pair, samples, recipes, seed, *, short=False, chunk=512, tile=128, diagnose=True, show=True
):
    """The object passed to the writer contains document tokens and repeat calibration only."""
    t0 = perf_counter()
    mx.clear_cache()
    mx.reset_peak_memory()
    doc = trial(pair) if short else pair.open()
    if show:
        print("writing", pair.article, len(doc.prefix), len(recipes), flush=True)
    (mem, native, refs), setup = timed(retained, net, doc, samples, recipes, chunk, tile)
    ident = commit(refs)
    write_peak = mx.get_peak_memory()
    if show:
        print(
            "ready", pair.article, ident, round(setup, 3), round(write_peak / 1.0e9, 3), flush=True
        )
    req = pair.requests()
    if req["free"] != doc.prefix[:8]:
        raise ArithmeticError("Header mismatch")
    tails = req["tails"][:2] if short else req["tails"]
    if short:
        tails = [tail[:48] for tail in tails]
    calls, serve = timed(answer, net, mem, native, tails, seed)
    read_peak = mx.get_peak_memory()
    rows = {}
    for c in calls:
        rows[c["row"], c["name"]] = np.asarray(c["logits"])
    exact = np.array([rows[i, "full"] for i in range(len(tails))])
    fast = np.array([rows[i, "native"] for i in range(len(tails))])
    drift = float(np.max(np.abs(fast - exact)))
    changed = int(np.sum(fast.argmax(1) != exact.argmax(1)))
    if drift > 0.5:
        raise ArithmeticError("Native cache and immutable prefix disagree")
    if show:
        print(
            "answered",
            pair.article,
            len(tails),
            len(calls),
            round(serve, 3),
            drift,
            changed,
            flush=True,
        )
    if diagnose:
        audit, cost = timed(evidence, net, mem, tails[0])
    else:
        audit, cost = [], 0.0
    return dict(
        article=pair.article,
        split=pair.split,
        seed=seed,
        short=short,
        writer=refs,
        commit=ident,
        n=len(tails),
        prefix=len(doc.prefix),
        repeat=len(doc.repeat),
        ask=sum(map(len, tails)),
        suffix=commit(tails),
        calls=calls,
        trace=audit,
        setup=setup,
        serve=serve,
        diagnostic=cost,
        peak_write=write_peak,
        peak_read=read_peak,
        peak_total=mx.get_peak_memory(),
        max_drift=drift,
        disagreements=changed,
        seconds=perf_counter() - t0,
    )


def direct(net, ids):
    h = net.model(tokens(ids))
    a = letter_logits(net, h)
    mx.eval(a)
    return np.array(a).astype(float)


def compare_short(net, pair, item):
    """Independent uncached attention across each whole short test prompt."""
    doc = trial(pair)
    if not item["short"] or item["article"] != pair.article:
        raise ValueError("Expected the locked smoke test")
    rows = []
    for i, tail in enumerate(pair.requests()["tails"][:2]):
        ids = doc.prefix + tail[:48]
        logits, seconds = timed(direct, net, ids)
        bought = next(o for o in item["calls"] if o["name"] == "full" and o["row"] == i)
        drift = float(np.max(np.abs(np.array(bought["logits"]) - logits)))
        rows.append(
            dict(
                row=i,
                n=len(ids),
                cache_error=item["max_drift"],
                one_error=drift,
                same=int(logits.argmax() == np.argmax(bought["logits"])),
                cold=seconds,
                warm=bought["seconds"],
            )
        )
    if max(r["one_error"] for r in rows) > 1.0 or any(
        not np.isfinite(list(r.values())).all() for r in rows
    ):
        raise ArithmeticError(rows)
    return rows


def inventory(item, sha):
    return {k: v for k, v in item.items() if k not in ("calls", "trace", "writer")} | dict(
        sha256=sha
    )
