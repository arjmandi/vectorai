"""Create immutable teacher replies for a new workload. Never use targets in this module."""

import sys
from time import perf_counter as clock

import numpy as np
import torch
from catboost import CatBoostClassifier
from safetensors.torch import load_file
from tokenizers import BertWordPieceTokenizer
from transformers import AutoModelForQuestionAnswering

from src.data import CACHE, OUT
from src.index import BM, features, pack, sorted_prior, terms, unpack
from src.pointer import anchors
from src.read import decode

from .aperture_embed import encode
from .aperture_head import Locator
from .challenge_transfer import view
from .common import write
from .literary_bert import PREFIX, Encoder
from .mrqa import data
from .witness_fetch import TASKS

ROOT = CACHE / "witness"


def path(task, part):
    return ROOT / (task + "-" + part + ".npz")


def record(dest, **x):
    temp = dest.with_suffix(".temporary.npz")
    np.savez(temp, **x)
    temp.replace(dest)


def cached(dest):
    with np.load(dest, allow_pickle=False) as f:
        return dict(f)


def tokenize():
    t = BertWordPieceTokenizer(str(CACHE / "reader" / "vocab.txt"), lowercase=True)._tokenizer
    t.no_padding()
    t.enable_truncation(max_length=384)
    return t


def teacher():
    return AutoModelForQuestionAnswering.from_pretrained(
        str(CACHE / "reader"), local_files_only=True
    ).eval()


@torch.inference_mode()
def reply(net, t, pairs, batch=24):
    codes = t.encode_batch(pairs)
    lengths = np.array([len(row.ids) for row in codes])
    order = np.argsort(lengths, kind="stable")
    ans = np.zeros((len(pairs), 8), "f")
    work = 0
    for start in range(0, len(order), batch):
        take = order[start : start + batch]
        width = int((lengths[take].max() + 7) // 8 * 8)
        x = np.zeros((len(take), width), "i8")
        types = np.zeros_like(x)
        for k, r in enumerate(take):
            x[k, : lengths[r]] = codes[r].ids
            types[k, : lengths[r]] = codes[r].type_ids
        out = net(
            input_ids=torch.from_numpy(x),
            attention_mask=torch.from_numpy((x != 0).astype("i8")),
            token_type_ids=torch.from_numpy(types),
        )
        logits = torch.stack((out.start_logits, out.end_logits), 2).numpy()
        work += x.size
        for k, r in enumerate(take):
            ans[r] = decode(logits[k, : lengths[r]], codes[r], pairs[r][1])
    if not np.isfinite(ans).all() or not np.array_equal(ans[:, 6], lengths):
        raise ValueError("Invalid response")
    return ans, work


def shortlist(task, d, e, model):
    filename = path(task, "shortlist")
    if filename.exists():
        return cached(filename)
    bank = []
    bill = []
    for b in range(0, len(d.docs), 1536):
        dst = path(task, "chunk" + str(b))
        if not dst.exists():
            start = clock()
            h, lengths = e.embed(d.docs[b : b + 1536], 384, 24)
            record(dst, code=pack(h), tokens=lengths.sum(), seconds=clock() - start)
        v = cached(dst)
        bank.append(v["code"])
        bill.append([v["tokens"], v["seconds"]])
        print(task, "documents", b, len(d.docs), round(float(v["seconds"]), 2), flush=True)
    total = np.sum(bill, 0)
    start = clock()
    db = unpack(np.vstack(bank))
    index = BM(d.docs)
    init = clock()
    ids = []
    raw = []
    used = 0
    for i in range(0, len(d.qs), 64):
        q = d.qs[i : i + 64]
        z, lengths = e.embed([PREFIX + s for s in q], 384, 32)
        used += lengths.sum()
        v, fields = features(
            z @ db.T, index.score(q), index.length, np.array([len(terms(s)) for s in q])
        )
        order, p = sorted_prior(model, fields)
        ids.append(np.take_along_axis(v, order[:, :8], axis=1))
        raw.append(p[:, :8])
    record(
        filename,
        ids=np.vstack(ids),
        prior=np.vstack(raw),
        write_dense=total[1],
        doc_tokens=total[0],
        encode=init - start,
        prepare=clock() - init,
        query_tokens=used,
    )
    return cached(filename)


@torch.inference_mode()
def location(task, d, r, e, head):
    dest = path(task, "input")
    if dest.exists():
        return cached(dest)
    ids = r["ids"]
    start = clock()
    q = view(encode(e, d.qs, "query", batch=32))
    paid = clock() - start
    selected = ids.ravel()
    docs = np.unique(selected)
    vals = np.empty((len(selected), 6), "d")
    links = np.zeros((len(selected), 5), "i")
    done = np.zeros(len(selected), bool)
    bill = []
    for a in range(0, len(docs), 384):
        block = docs[a : a + 384]
        pick = np.flatnonzero((selected >= block[0]) & (selected <= block[-1]))
        local = np.searchsorted(block, selected[pick])
        assert np.array_equal(block[local], selected[pick])
        filename = path(task, "point" + str(a))
        if not filename.exists():
            start = clock()
            bank = view(encode(e, [d.docs[i] for i in block], "doc", batch=24))
            stage = clock()
            order = np.argsort(bank.length[local], kind="stable")
            out = np.empty((len(pick), 6), "d")
            coords = np.empty((len(pick), 5), "i")
            for h in range(0, len(pick), 96):
                ix = order[h : h + 96]
                loc = local[ix]
                raw = head(*q.batch(pick[ix] // 8), *bank.batch(loc)[:3])
                y = out[ix] = anchors(raw.numpy())
                lo, hi = y[:, :2].astype(int).T
                if (lo < 0).any() or (hi > bank.length[loc]).any() or (hi <= lo).any():
                    raise ValueError("Bad locator")
                left, right = bank.ptr[loc] + lo, bank.ptr[loc] + hi - 1
                coords[ix] = np.column_stack(
                    [
                        bank.slots[left, 0],
                        bank.slots[right, 1],
                        bank.ids[left].numpy(),
                        bank.ids[right].numpy(),
                        bank.length[loc],
                    ]
                )
            record(
                filename,
                ix=pick,
                docs=selected[pick],
                out=out,
                coords=coords,
                seconds=clock() - stage,
                read=stage - start,
            )
            del bank
        log = cached(filename)
        assert np.array_equal(log["ix"], pick) and np.array_equal(log["docs"], selected[pick])
        vals[pick] = log["out"]
        links[pick] = log["coords"]
        bill.append([log["seconds"], log["read"]])
        done[pick] = True
        print(task, "anchor", a, len(docs), round(sum(bill[-1]), 2), flush=True)
    assert done.all()
    sums = np.sum(bill, 0)
    meta = {
        k: v
        for k, v in zip(
            ["starts", "ends", "initial", "last", "lengths"],
            links.reshape(*ids.shape, 5).transpose(2, 0, 1),
            strict=True,
        )
    }
    record(
        dest,
        rows=np.arange(len(ids)),
        prior=r["prior"],
        ids=ids,
        head=vals.reshape(*ids.shape, 6),
        question=q.length,
        lead=q.ids[q.ptr[:-1]].numpy(),
        **meta,
        query=paid,
        read=sums[1],
        logic=sums[0],
    )
    return cached(dest)


def complete(task, d, ids, t, net):
    dest = path(task, "paid")
    if dest.exists():
        return cached(dest)
    chunks = []
    times = []
    for start in range(0, len(ids), 128):
        p = path(task, "response" + str(start))
        ix = ids[start : start + 128]
        if not p.exists():
            begin = clock()
            pairs = [(d.qs[start + i], d.docs[j]) for i, row in enumerate(ix) for j in row]
            obs, work = reply(net, t, pairs)
            record(
                p, ids=ix, answers=obs.reshape(len(ix), 8, 8), padded=work, seconds=clock() - begin
            )
        log = cached(p)
        assert np.array_equal(log["ids"], ix)
        chunks.append(log["answers"])
        times.append([log["seconds"], log["padded"]])
        print(task, "replies", start, len(ids), round(float(log["seconds"]), 2), flush=True)
    full = np.vstack(chunks)
    sums = np.sum(times, 0)
    record(dest, ids=ids, raw=full, seconds=sums[0], padded=sums[1])
    return cached(dest)


def measure(args):
    ROOT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = CatBoostClassifier().load_model(str(OUT / "prior.cbm"))
    encoder = Encoder()
    head = Locator()
    head.load_state_dict(load_file(str(OUT / "aperture-main.safetensors")))
    head.eval()
    net = teacher()
    t = tokenize()
    log = []
    for task in args:
        assert task in TASKS
        d = data(task)
        print(task, len(d.qs), len(d.docs), flush=True)
        a = shortlist(task, d, encoder, model)
        b = location(task, d, a, encoder, head)
        c = complete(task, d, b["ids"], t, net)
        assert np.array_equal(a["ids"], c["ids"]) and np.array_equal(b["ids"], c["ids"])
        log.append(
            dict(
                task=task,
                n=len(d.qs),
                docs=len(d.docs),
                raw=d.records,
                texts=d.contexts,
                seconds=float(a["write_dense"]),
                bm=float(a["encode"]),
                ranking=float(a["prepare"]),
                documents_tokens=int(a["doc_tokens"]),
                questions_tokens=int(a["query_tokens"]),
                anchor=float(b["read"]),
                head=float(b["logic"]),
                query=float(b["query"]),
                reader=float(c["seconds"]),
                tokens=int(c["raw"][:, :, 6].sum()),
                padded=int(c["padded"]),
            )
        )
        write("witness_build_" + args[0], log)


if __name__ == "__main__":
    measure(sys.argv[1:])
