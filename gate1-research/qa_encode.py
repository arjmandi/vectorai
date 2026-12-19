"""Question-free contextual target and a shared inverse trained only on news."""

import json
import resource
from time import perf_counter as clock

import numpy as np
from qa_data import CACHE, READER, ROOT, TRAIN, WINDOW, checked_model, cohorts, freeze

from common import digest, save_array, save_json, verify

D = 384
LAYER = 3
TRAIN_FILE = CACHE / "states.npy"
BASIS = CACHE / "inverse.npz"
RECEIPT = ROOT / "qa-encoder.json"


def qa_model(path=READER):
    import torch
    from transformers import AutoModelForQuestionAnswering

    torch.set_num_threads(3)
    return AutoModelForQuestionAnswering.from_pretrained(
        path, local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).eval()


def embeddings(model):
    return model.bert.embeddings.word_embeddings.weight.detach().numpy()


def encode(model, raw, progress=False):
    """Run only the first three blocks of the public QA encoder. The question is absent."""
    import torch

    start = clock()
    batch = 24
    net = model.bert
    out = []
    with torch.inference_mode():
        for i in range(0, len(raw), WINDOW * batch):
            block = raw[i : i + WINDOW * batch]
            lens = [len(block[j : j + WINDOW]) for j in range(0, len(block), WINDOW)]
            width = max(lens) + 2
            ids = np.zeros((len(lens), width), dtype=np.int64)
            for j, n in enumerate(lens):
                ids[j, 0] = 101
                ids[j, 1 : n + 1] = block[j * WINDOW : j * WINDOW + n]
                ids[j, n + 1] = 102
            x = torch.from_numpy(ids)
            types = torch.ones_like(x)
            types[:, 0] = 0
            h = net.embeddings(input_ids=x, token_type_ids=types)
            # Do not infer the attention mask from the actual words.
            pad = torch.arange(width)[None, :] >= torch.tensor(lens)[:, None] + 2
            mask = pad[:, None, None, :].float() * torch.finfo(h.dtype).min
            for mod in net.encoder.layer[:LAYER]:
                h = mod(h, attention_mask=mask)[0]
            a = h.numpy()
            out.extend(a[j, 1 : n + 1].copy() for j, n in enumerate(lens))
            if progress and i % (WINDOW * batch * 8) == 0:
                print(i, len(raw), round(clock() - start, 2), flush=True)
    y = np.concatenate(out)
    assert y.shape == (len(raw), D) and np.isfinite(y).all()
    return y


def train_words(seen):
    return np.concatenate([d.ids for d in seen["train"]])[:TRAIN].astype(int)


def design(h):
    return np.column_stack((h, np.eye(WINDOW, dtype="f4")[np.arange(len(h)) % WINDOW]))


def fit_inverse(y, w):
    # Ridges are fixed ex ante. Rows are centered with an unregularized intercept.
    x = design(y).astype("f8")
    a = x.mean(0)
    b = w.mean(0, dtype="f8")
    x -= a
    gram = x.T @ x
    ridge = np.diag(gram).mean() * 0.0001
    m = np.linalg.solve(gram + ridge * np.eye(x.shape[1]), x.T @ (w - b))
    return dict(
        inverse=m[:D].astype("f4"),
        position=(m[D:] + b - a @ m).astype("f4"),
        mean=y.mean(0, dtype="f8").astype("f4"),
    )


def fit():
    start = clock()
    tok = checked_model()
    samples = cohorts(tok)
    source = freeze(samples)
    CACHE.mkdir(exist_ok=True, parents=True)
    m = qa_model()
    raw = train_words(samples)
    t = clock()
    states = encode(m, raw, True)
    timing = clock() - t
    save_array(TRAIN_FILE, states)
    t = clock()
    vec = embeddings(m)
    bank = fit_inverse(states, vec[raw])
    np.savez(BASIS, **bank)
    meta = dict(
        split=source,
        layer=LAYER,
        rows=len(raw),
        state_sha=digest(TRAIN_FILE),
        shape=states.shape,
        frame_sha=digest(BASIS),
        bytes=BASIS.stat().st_size,
        encode_s=timing,
        fit_s=clock() - t,
        total_s=clock() - start,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_json(RECEIPT, meta)
    print(meta, flush=True)


def frame():
    z = json.loads(RECEIPT.read_text())
    with np.load(verify(BASIS, z["frame_sha"]), allow_pickle=False) as dat:
        return dict(dat)


def training():
    z = json.loads(RECEIPT.read_text())
    return np.load(verify(TRAIN_FILE, z["state_sha"]), allow_pickle=False, mmap_mode="r")


if __name__ == "__main__":
    fit()
