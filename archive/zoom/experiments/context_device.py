"""Independent paired vector checks and a compatible Apple Silicon encoder for the book writer."""

import sys
from time import perf_counter as clock

import mlx.core as mx
import numpy as np
import torch

from src.fragments import windows
from src.net import Net, late_vectors, normalize

from .common import write
from .hop_encode import array
from .literary_bert import PREFIX
from .volume_data import full


class Single:
    def __init__(self, dtype):
        self.model = Net("bge", dtype)

    def embed(self, texts, limit, batch=32):
        m = self.model
        m.t.enable_truncation(max_length=limit)
        data = m.t.encode_batch(texts)
        work = np.array([len(row.ids) for row in data])
        out = np.zeros((len(data), 384), "f")
        idx = np.argsort(work, kind="stable")
        for a in range(0, len(data), 32):
            sel = idx[a : a + 32]
            width = min(int((work[sel].max() + 7) // 8 * 8), limit)
            ids = np.full((len(sel), width), m.pad, "i")
            for i, j in enumerate(sel):
                ids[i, : work[j]] = data[j].ids
            out[sel] = m.predict(ids)
        return normalize(out), work


class Multiple:
    def __init__(self, dtype):
        self.net = Net("colbert", dtype)

    def encode_document(self, docs, batch_size=16, show_progress_bar=False):
        return late_vectors(self.net, docs)

    def encode_query(self, questions, batch_size=32, show_progress_bar=False):
        return late_vectors(self.net, questions, query=True)


def parity(phase):
    from .words_front import Builder

    if phase == "cpu":
        mx.set_default_device(mx.cpu)
    else:
        assert phase == "gpu"
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    reference = Builder()
    group = full(16)
    q = group["questions"]
    docs = group["docs"]
    sizes = np.array([len(s.split()) for s in docs])
    ids = np.argsort(sizes, kind="stable")[np.linspace(0, len(sizes) - 1, 97).astype(int)]
    texts = [docs[i] for i in ids]
    _, _, segments = windows(texts)
    _, _, stubs = windows(q, True)
    h = [PREFIX + t for t in q]
    forms = {
        "document": (texts, 512),
        "query": (q, 256),
        "prompt": (h, 256),
        "parts": (segments[:128], 128),
        "phrases": ([PREFIX + t for t in stubs], 128),
    }
    prior = {k: reference.dense.embed(s, cap) for k, (s, cap) in forms.items()}
    multi = {
        "late_doc": reference.multi.encode_document(texts, batch_size=16, show_progress_bar=False),
        "late_query": reference.multi.encode_query(q, batch_size=32, show_progress_bar=False),
    }
    log = []
    for typ in ("float32", "float16") if phase == "gpu" else ("float32",):
        dtype = getattr(mx, typ)
        enc = Single(dtype)
        other = Multiple(dtype)

        def record(key, y, v, elapsed, typ=typ):
            sizes = np.array([len(x) for x in y])
            found = np.array([len(x) for x in v])
            print(
                typ,
                key,
                len(y),
                len(v),
                int((sizes != found).sum()),
                sizes.max(),
                found.max(),
                flush=True,
            )
            np.testing.assert_array_equal(sizes, found)
            gold = np.vstack([array(p) for p in y])
            trial = np.vstack([array(p) for p in v])
            diff = np.abs(gold - trial)
            cosine = (normalize(gold) * normalize(trial)).sum(1)
            assert np.isfinite(diff).all()
            log.append(
                dict(
                    precision=typ,
                    channel=key,
                    n=len(y),
                    rows=len(gold),
                    peak=diff.max(),
                    mean=diff.mean(),
                    worst_cos=cosine.min(),
                    avg_cos=cosine.mean(),
                    seconds=elapsed,
                )
            )
            print(float(diff.max()), float(cosine.min()), flush=True)

        for k, (s, cap) in forms.items():
            begin = clock()
            y, lens = enc.embed(s, cap)
            ref, length = prior[k]
            np.testing.assert_array_equal(lens, length)
            record(k, ref, y, clock() - begin)
        for key in ("late_query", "late_doc"):
            start = clock()
            values = other.encode_document(texts) if key == "late_doc" else other.encode_query(q)
            record(key, multi[key], values, clock() - start)
    write("context_device_" + phase, log)
    if any(row["avg_cos"] < 0.999 or row["worst_cos"] < 0.92 for row in log):
        raise ValueError("Check local model compatibility")


if __name__ == "__main__":
    parity(sys.argv[1])
