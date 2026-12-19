"""Calibration checks. No evaluation excerpts used for fitting or selection."""

import numpy as np
from natural_code import encode, solve
from natural_fit import write_ids
from natural_score import prior
from prose_data import ROOT, tokenizer

from common import save_json
from frame_fit import asset as prefix
from lexical_data import TRAIN, hidden, labels
from lexical_read import classify
from lexical_score import NEG
from particles_data import HEAD, asset, compress, frame
from recalibrate import discriminant


def inventory():
    tok = tokenizer()
    head = np.load(asset(HEAD))
    frm = frame()
    tgt = (*NEG, "now", "then", "before", "after", "already", "still")
    types = np.array([tok.token_to_id(t) for t in tgt])
    y = np.vstack([hidden(b) for b in TRAIN])
    true = np.concatenate([labels(b) for b in TRAIN])
    pred = classify(compress(y, frm), head)
    direct = discriminant(y, true, len(head[-1]))
    pred384 = classify(y, direct)
    stats = {}
    for i, word in zip(types, tgt, strict=True):
        stats[word] = dict(
            positions=int((true == i).sum()),
            raw64=int(np.sum((true == i) & (pred == i))),
            raw384=int(np.sum((true == i) & (pred384 == i))),
        )
    banks = {"prefix": np.load(prefix("prefix_full"))}
    for p in (0, 1):
        _, model = prior(p, "ode")
        banks[str(p)] = model["centers"]
        cap = int(len(y) * 2.65 / 8) + 32
        ids = write_ids(y, model["centers"], model["frequency"], p, frm, head, cap)
        yq = solve(encode(ids, model["frequency"], p, "ode", cap), model, frm)
        guess = classify(compress(yq, frm), head)
        for i, word in zip(types, tgt, strict=True):
            stats[word][f"ode{p}"] = int(np.sum((true == i) & (guess == i)))
    for k, b in banks.items():
        ids = classify(compress(b, frm), head)
        for word, i in zip(tgt, types, strict=True):
            stats[word][f"centers_{k}"] = int((ids == i).sum())
    save_json(ROOT / "contrast-check.json", dict(train=list(TRAIN), words=stats))
    for k in ("now", "not"):
        print(k, stats[k])


if __name__ == "__main__":
    inventory()
