"""Time the reference model and a pruned final read on identical paid pairs."""

import numpy as np
import torch

from src.final_read import score

from .common import write
from .dictionary_scores import path, settings
from .race_data import encode, fill, tokenizer
from .race_model import model, predict
from .volume_data import full


def infer(net, tokens, batch=16):
    seq = np.argsort(np.asarray(list(map(len, tokens))), kind="stable")
    values = np.empty(len(tokens), "f")
    for start in range(0, len(seq), batch):
        ix = seq[start : start + batch]
        x = torch.from_numpy(fill([tokens[i] for i in ix]))
        values[ix] = score(net, x).numpy()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite score")
    return values


def run():
    from time import perf_counter as clock

    torch.set_num_threads(2)
    name = settings()[1]
    family, ep = name.rsplit("-", 1)
    net = model(family, int(ep))
    t = tokenizer()
    x = full(16)
    with np.load(path(16)) as f:
        ids = f["ids"]
    pairs = [(q, x["docs"][id_]) for q, row in zip(x["questions"], ids, strict=True) for id_ in row]
    g = np.random.default_rng(2160)
    ix = g.choice(len(pairs), 384, replace=False)
    tokens = encode(t, [pairs[i] for i in ix])
    a = predict(net, tokens[:32])
    b = infer(net, tokens[:32])
    print("sample", np.max(abs(a - b)), flush=True)
    np.testing.assert_allclose(a, b, rtol=0.0, atol=6.0e-5)
    results = []
    for trial in range(3):
        part = tokens[128 * trial : 128 * trial + 128]
        actions = ["base16", "last8", "last16", "last32"]
        g.shuffle(actions)
        table = {}
        for op in actions:
            start = clock()
            pred = predict(net, part) if op == "base16" else infer(net, part, int(op[4:]))
            dt = clock() - start
            table[op] = (dt, pred)
        for op in actions:
            dt, v = table[op]
            err = abs(v - table["base16"][1])
            row = dict(
                trial=trial,
                model=name,
                method=op,
                pairs=len(part),
                tokens=sum(map(len, part)),
                maximum=err.max(),
                mean=err.mean(),
                seconds=dt,
            )
            results.append(row)
            print(row, flush=True)
            assert err.max() < 6.0e-5
        write("edition_kernel", results)


if __name__ == "__main__":
    run()
