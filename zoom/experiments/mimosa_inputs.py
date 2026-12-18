"""Re-encode every slice independently, before the training signal is attached."""

import sys

import numpy as np

from src.data import CACHE, OUT
from src.guten import check
from src.mimosa import CLS, HOME, KEEP, SEP, UNK, Batch, build, path
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write


def seal():
    check_seals(
        "MIMOSA-PLAN",
        "MIMOSA-CORE",
        "MIMOSA-CODE",
        "GUTEN-OBSERVATIONS",
        "GUTEN-DATA",
        "TAMARIND-INPUTS",
    )


def tokenizer():
    from tokenizers import BertWordPieceTokenizer

    vocab = CACHE / "reader" / "vocab.txt"
    check({r["tokenizer"] for r in table("tamarind_inputs")} == {digest(vocab)})
    t = BertWordPieceTokenizer(str(vocab), lowercase=True)._tokenizer
    t.no_padding()
    t.no_truncation()
    check([t.token_to_id(k) for k in ("[PAD]", "[UNK]", "[CLS]", "[SEP]")] == [0, UNK, CLS, SEP])
    return t


def reopen(r):
    f = path(r["book"])
    check(f.stat().st_size == int(r["bytes"]) and digest(f) == r["sha"])
    with np.load(f) as z:
        a = Batch(**z).verify()
    check(all(int(r[k]) == v for k, v in a.stats().items()))
    return a


def run(act):
    from .guten_data import catalog, inputs

    seal()
    check(act in ("export", "verify", "replay"))
    if act != "export":
        check_seals("MIMOSA-INPUTS")
        saved = table("mimosa_inputs")
    if act != "replay":
        t = tokenizer()
    HOME.mkdir(exist_ok=True)
    records = []
    with np.load(OUT / "guten_ranks.npz") as f:
        check(f["methods"][-1] == "all")
        ranks = f["ranks"][:, :, -1, :KEEP]
        ids = f["order"]
    rows = zip(catalog(), table("guten_capture"), ranks, ids, strict=True)
    for i, (meta, hist, current, idx) in enumerate(rows):
        check(meta["book"] == hist["book"] == str(idx) and meta["input"] == hist["input"])
        f = path(idx)
        if act == "replay":
            panel = reopen(saved[i])
        else:
            panel = build(inputs(meta), current, t)
            if act == "export":
                check(not f.exists())
            else:
                check(f.exists())
            save(f, vars(panel))
        check(np.array_equal(panel.index, current))
        r = dict(
            book=idx,
            split=meta["split"],
            identity=meta["input"],
            **panel.stats(),
            bytes=f.stat().st_size,
            sha=digest(f),
        )
        if act == "export":
            reopen(r)
        else:
            check(saved[i] == {k: str(v) for k, v in r.items()})
        records.append(r)
        if (i + 1) % 5 == 0:
            print(act, i + 1, idx, r["windows"], r["words"], r["active"], r["unknown"])
    check(len(records) == 100)
    if act == "export":
        write("mimosa_inputs", records)


if __name__ == "__main__":
    run(*sys.argv[1:])
