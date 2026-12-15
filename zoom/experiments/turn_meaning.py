"""Independent semantic diagnostics on completed, locally saved generations."""

import gc
import sys
import time

import numpy as np
import orjson
import pandas as pd

from src.data import RESULTS, key
from src.turns import COSTS

from .common import score, write
from .hop_data import chapter
from .nli_setup import HOME
from .turn_inputs import ROOT, answers
from .turn_score import unknown

PROMPTS = ("memory", "gold", "cap4", "fixed96", "large", "free", "progress")
AXES = ("agree", "support", "sufficient", "contradiction")


def strings():
    issued = pd.read_csv(RESULTS / "turn_pool3_issued.csv")
    gold = answers()
    qs = {j: chapter(j)["questions"] for j in issued.book.unique()}
    actual = {}
    for i in [1, 2, 3]:
        saved = orjson.loads((ROOT / f"test{i}-outputs.json").read_bytes())
        for out in saved["records"]:
            for rec in out["results"]:
                who = out["item"], rec["role"], rec["level"]
                if who in actual:
                    raise ValueError("Repeated issue")
                actual[who] = rec["text"].strip()
    if len(actual) != len(issued):
        raise ValueError("Check number of answers")
    texts = {}
    refs = {}
    rows = []
    for row in issued[issued.role.isin(PROMPTS)].itertuples(index=False):
        text = actual[row.item, row.role, row.level]
        ref = gold[qs[row.book][row.index]].strip()
        assert key(text) == row.answer and unknown(text) == row.abstain
        role = f"step{COSTS[row.level]}" if row.role == "progress" else row.role
        label = (row.item, role)
        if label in texts:
            raise ValueError("Nonunique answer")
        texts[label] = text
        refs[row.item] = ref
        rows.append(
            dict(
                book=row.book,
                item=row.item,
                wave=row.wave,
                hop=row.hop,
                method=role,
                answer=row.answer,
                f1=row.f1,
                em=row.em,
                complete=row.complete,
                fraction=row.fraction,
                abstain=row.abstain,
                length=row.length,
                generated=row.generated,
                limited=row.limited,
            )
        )
    data = pd.DataFrame(rows)
    assert len(data) == 2280 and len(refs) == 228
    return data, texts, refs


def add_controls(data, texts, refs):
    rows = []
    for _, v in data[data.method == "gold"].groupby("book"):
        base = v.sort_values("item").reset_index(drop=True)
        other = np.roll(base.item.to_numpy(), -1)
        for i, row in base.iterrows():
            for method, j in [("self", row["item"]), ("rotate", other[i])]:
                item = row["item"]
                text = refs[j]
                assert (method == "self") == (j == item)
                em, f1 = score(text, [refs[item]])
                rows.append(
                    dict(
                        row.to_dict(),
                        method=method,
                        answer=key(text),
                        f1=f1,
                        em=em,
                        abstain=0,
                        complete=np.nan,
                        fraction=np.nan,
                        length=len(text.split()),
                        generated=np.nan,
                        limited=np.nan,
                    )
                )
                texts[item, method] = text
    return pd.concat([data, pd.DataFrame(rows)], ignore_index=True)


def cosine(pairs):
    from .article_cosine import Independent

    net = Independent()
    words = list(dict.fromkeys(t for pair in pairs for t in pair))
    ids = {t: i for i, t in enumerate(words)}
    v, extra = net.embed(words)
    left, right = zip(*((ids[a], ids[b]) for a, b in pairs), strict=True)
    values = (v[list(left)] * v[list(right)]).sum(1)
    return values, dict(strings=len(words), cosine_chunks=extra)


def implication(pairs):
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(HOME, local_files_only=True).eval()
    labels = [model.config.id2label[i].lower() for i in range(3)]
    assert labels == ["entailment", "neutral", "contradiction"]
    tok = Tokenizer.from_file(str(HOME / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    unique = list(dict.fromkeys((*pairs, *[(b, a) for a, b in pairs])))
    ids = {value: i for i, value in enumerate(unique)}
    enc = [o.ids for o in tok.encode_batch(unique)]
    lens = np.array([len(row) for row in enc])
    if lens.max() > 512:
        raise ValueError(f"Maximum answer pair is {lens.max()} tokens")
    order = np.argsort(lens, kind="stable")
    values = np.zeros((len(enc), 3), float)
    start = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, len(order), 16):
            sel = order[i : i + 16]
            x = np.zeros((len(sel), lens[sel[-1]]), np.int64)
            for k, idx in enumerate(sel):
                x[k, : lens[idx]] = enc[idx]
            mask = np.arange(x.shape[1])[None, :] < lens[sel, None]
            logits = model(
                input_ids=torch.from_numpy(x), attention_mask=torch.from_numpy(mask.astype("i8"))
            ).logits
            values[sel] = torch.softmax(logits, -1).numpy()
            if i % 256 == 0:
                print(i, len(order), x.shape[1], round(time.perf_counter() - start, 1), flush=True)
    np.testing.assert_allclose(values.sum(1), 1.0, atol=2e-6)
    # Pairs enter as reference, response. First direction estimates support
    # for the answer, second estimates sufficiency to recover the reference.
    forward = values[[ids[a, b] for a, b in pairs]]
    reverse = values[[ids[b, a] for a, b in pairs]]
    scores = np.column_stack(
        [
            np.minimum(forward[:, 0], reverse[:, 0]),
            forward[:, 0],
            reverse[:, 0],
            np.maximum(forward[:, 2], reverse[:, 2]),
        ]
    )
    return scores, dict(pairs=len(order), tokens=lens.sum(), max_len=lens.max())


def run(phase):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    d, texts, refs = strings()
    d = add_controls(d, texts, refs)
    if phase == "pilot":
        d = d.iloc[np.r_[0:18, len(d) - 5 : len(d)]].copy()
    elif phase != "test":
        raise ValueError(phase)
    pairs = [(refs[r.item], texts[r.item, r.method]) for r in d.itertuples(index=False)]
    prefix = f"turn_meaning_{phase}"
    start = time.perf_counter()
    cos, c = cosine(pairs)
    mid = time.perf_counter()
    d["cosine"] = np.where(d.abstain, 0.0, cos)
    d.to_csv(RESULTS / f"{prefix}_cosine.csv", index=False)
    gc.collect()
    nli, w = implication(pairs)
    end = time.perf_counter()
    for i, k in enumerate(AXES):
        d[k] = np.where(d.abstain, 0.0, nli[:, i])
    d.to_csv(RESULTS / f"{prefix}_items.csv", index=False)
    write(
        prefix + "_work",
        [dict(rows=len(pairs), similarity_s=mid - start, nli_s=end - mid, **c, **w)],
    )
    print(len(d), round(mid - start, 2), round(end - mid, 2), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
