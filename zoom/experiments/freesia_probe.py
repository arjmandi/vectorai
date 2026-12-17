"""One ungraded development book. Measure generation without opening the test split."""

from time import perf_counter as clock

import numpy as np

from src.freesia import MAX_NEW, batches, cut, prepare
from src.guten import Shelf, check
from src.velocity_store import check_seals

from .azalea_display import restore
from .common import write
from .guten_data import catalog, inputs
from .magnolia_inputs import MODEL, tokenizer
from .rooted_data import tab


def load():
    from transformers import T5ForConditionalGeneration

    model = (
        T5ForConditionalGeneration.from_pretrained(MODEL, local_files_only=True)
        .eval()
        .requires_grad_(False)
    )
    check(model.config.decoder_start_token_id == 0 and model.config.eos_token_id == 1)
    return model


def native(model, inputs):
    import torch

    x = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(t) for t in inputs], batch_first=True, padding_value=0
    )
    with torch.inference_mode():
        out = model.generate(
            input_ids=x,
            attention_mask=(x != 0).long(),
            num_beams=1,
            do_sample=False,
            max_new_tokens=MAX_NEW,
            use_cache=True,
            pad_token_id=0,
            eos_token_id=1,
        )
    return [cut(row) for row in out.tolist()]


def example():
    check_seals(
        "FREESIA-PLAN",
        "FREESIA-PROBE-CODE",
        "AZALEA-VAL-DISPLAYS",
        "AZALEA-DISPLAY-CODE",
        "MAGNOLIA-INPUT-CODE",
        "GUTEN-DATA",
    )
    t = tokenizer()
    m = catalog("val")[0]
    b = inputs(m)
    d = restore(m, tab("azalea_val_displays")[0])
    p = prepare(Shelf.build(b.chunks), b.questions, [("azalea", d)], "azalea.prior__coupled", t)
    return m, p


def probe(m, data, method, rows, labels, max_batch=24):
    results = []
    ids = [data.ids[i] for i in rows]
    single = []
    for k in (1, max_batch):
        calls = {}
        elapsed = 0.0
        for ix in batches(ids, k):
            start = clock()
            reply = method([ids[i] for i in ix])
            elapsed += clock() - start
            for i, y in zip(ix, reply, strict=True):
                calls[i] = y
        answers = [calls[i] for i in range(len(ids))]
        if not single:
            single = answers
        row = dict(
            book=m["book"],
            method=labels,
            requests=len(ids),
            logical=data.lookup.size,
            distinct=len(data.ids),
            max_length=max(map(len, data.ids)),
            calls=len(list(batches(ids, k))),
            limit=k,
            tokens=sum(map(len, ids)),
            output=sum(map(len, answers)),
            capped=sum(v[-1] != 1 for v in answers),
            changed=sum(u != v for u, v in zip(single, answers, strict=True)),
            seconds=elapsed,
            sha=data.key(),
        )
        results.append(row)
        print(labels, k, row["tokens"], row["output"], row["changed"], elapsed, flush=True)
    return results


def main():
    m, data = example()
    net = load()
    order = np.argsort(list(map(len, data.ids)), kind="stable")
    selected = order[np.linspace(0, len(order) - 1, 48).astype(int)]
    native(net, [data.ids[int(selected[0])]])
    v = probe(m, data, lambda x: native(net, x), selected, "native")
    write("freesia_probe", v)


if __name__ == "__main__":
    main()
