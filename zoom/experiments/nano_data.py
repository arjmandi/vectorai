"""Read the pinned NanoBEIR-en release. No relevance is used for encoding or search."""

from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np
import pyarrow.parquet as pq

from .common import write
from .transfer_fetch import HOME

BENCH = HOME / "bench"
DOMAINS = tuple(sorted(p.name.split("-")[0] for p in (BENCH / "corpus").glob("*.parquet")))


def records(domain, kind):
    if domain not in DOMAINS or kind not in ("queries", "corpus", "qrels", "bm25"):
        raise ValueError("Check dataset and split")
    return pq.read_table(BENCH / kind / (domain + "-00000-of-00001.parquet")).to_pylist()


@dataclass
class Material:
    name: str
    qid: dict
    did: dict
    questions: list
    corpus: list

    def labels(self):
        target = [set() for _ in self.qid]
        for pair in records(self.name, "qrels"):
            target[self.qid[pair["query-id"]]].add(self.did[pair["corpus-id"]])
        return target

    def supplied(self):
        rows = [None] * len(self.qid)
        for row in records(self.name, "bm25"):
            i = self.qid[row["query-id"]]
            assert rows[i] is None
            rows[i] = np.array([self.did[k] for k in row["corpus-ids"]], "i")
        return rows


def load(name):
    def group(part):
        x = records(name, part)
        items = {r["_id"]: j for j, r in enumerate(x)}
        assert len(items) == len(x)
        text = [r["text"] for r in x]
        assert all(isinstance(s, str) for s in text)
        return items, text

    q, qs = group("queries")
    d, docs = group("corpus")
    return Material(name, q, d, qs, docs)


def path(name):
    return HOME / (name + "-bge.npz")


def encode():
    import torch

    from .literary_bert import PREFIX, Encoder

    assert len(DOMAINS) == 13
    torch.set_num_threads(2)
    s = clock()
    t = Encoder()
    cold = clock() - s
    rows = []
    for name in DOMAINS:
        b = load(name)
        p = path(name)
        if not p.exists():
            s = clock()
            d, ld = t.embed(b.corpus, 512, 16)
            a = clock()
            y, ly = t.embed(b.questions, 512, 16)
            u = clock()
            z, lz = t.embed([PREFIX + q for q in b.questions], 512, 16)
            h = clock()
            temp = p.with_suffix(".temporary.npz")
            np.savez(
                temp,
                d=d,
                raw=y,
                bge=z,
                ld=ld,
                lr=ly,
                lb=lz,
                build=a - s,
                plain=u - a,
                instruction=h - u,
                load=cold,
            )
            temp.replace(p)
        with np.load(p) as f:
            assert f["d"].shape == (len(b.corpus), 384) and f["raw"].shape == (
                len(b.questions),
                384,
            )
            rows.append(
                dict(
                    task=name,
                    documents=len(b.corpus),
                    questions=len(b.questions),
                    docs=f["ld"].sum(),
                    raw=f["lr"].sum(),
                    bge=f["lb"].sum(),
                    capped=(f["ld"] == 512).sum(),
                    sticky=f["d"].nbytes,
                    bytes=p.stat().st_size,
                    **{k: float(f[k]) for k in ("build", "plain", "instruction", "load")},
                )
            )
        write("nano_bge", rows)
        print(name, len(b.corpus), len(b.questions), round(rows[-1]["build"], 2), flush=True)


if __name__ == "__main__":
    encode()
