"""CPU encodings. The input of each prediction is a sentence or a question, never an answer."""

import argparse
import hashlib
from time import perf_counter

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForSequenceClassification

from src.checklists import HOME, multirc
from src.data import CACHE

from .literary_bert import PREFIX, Encoder


@torch.inference_mode()
def score(pairs, batch=48):
    net = AutoModelForSequenceClassification.from_pretrained(
        str(CACHE / "msmarco"), local_files_only=True
    ).eval()
    tok = Tokenizer.from_file(str(CACHE / "msmarco/tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=256)
    n = 0
    values = np.empty(len(pairs), "f")
    work = np.empty(len(pairs), "i")
    start = perf_counter()
    for pos in range(0, len(pairs), 4096):
        group = tok.encode_batch(pairs[pos : pos + 4096])
        lengths = np.array([len(t.ids) for t in group])
        order = np.argsort(lengths, kind="stable")
        for low in range(0, len(order), batch):
            ids = order[low : low + batch]
            words = np.zeros((len(ids), int(lengths[ids].max())), "i8")
            types = np.zeros_like(words)
            for i, j in enumerate(ids):
                words[i, : lengths[j]] = group[j].ids
                types[i, : lengths[j]] = group[j].type_ids
            x = torch.from_numpy(words)
            y = net(
                input_ids=x, attention_mask=(x != 0).long(), token_type_ids=torch.from_numpy(types)
            ).logits
            values[pos + ids] = y[:, 0].cpu().numpy()
            work[pos + ids] = lengths[ids]
            n += x.numel()
        print("cross", pos + len(group), n, round(perf_counter() - start, 2), flush=True)
    return values, work, n


def encode(split):
    requests = [r for r, _ in multirc(split)]
    parts = [s for r in requests for s in r.parts]
    questions = [PREFIX + q for r in requests for q in r.questions]
    pairs = [(q, s) for r in requests for s in r.parts for q in r.questions]
    start = perf_counter()
    net = Encoder()
    init = perf_counter()
    passage, npass = net.embed(parts, 256)
    read = perf_counter()
    query, nq = net.embed(questions, 256)
    end = perf_counter()
    del net
    print(
        split, "encoded", len(parts), len(questions), len(pairs), round(end - start, 2), flush=True
    )
    response, ncross, padded = score(pairs)
    done = perf_counter()
    tag = hashlib.sha256(repr(pairs).encode()).hexdigest()
    dest = HOME / f"multi-{split}.npz"
    tmp = dest.with_suffix(".temporary.npz")
    np.savez(
        tmp,
        passage=passage,
        query=query,
        response=response,
        tag=tag,
        npass=npass,
        nq=nq,
        ncross=ncross,
        padded=padded,
        elapsed=np.diff([start, init, read, end, done]),
    )
    tmp.replace(dest)
    print(split, "completed", len(response), round(done - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("splits", nargs="+", choices=("train", "val", "test"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for split in args.splits:
        encode(split)
