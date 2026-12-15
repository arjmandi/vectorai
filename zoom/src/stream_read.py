"""One raw question at a time. Every timed call returns actual scores and source offsets."""

from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from .compass import Packet
from .index import BM
from .stream import RULES, index
from .water import Posts
from .water_live import Live

SEARCH = ("block08", "post4", "mean_take8")
MODES = ("context", "static")
ARMS = tuple((u, v) for u in MODES for v in SEARCH) + (("bm", "bm"),)
WARM = "Who had noticed the different names in the letter?"


def schedule(count, book):
    if count < 1 or book < 0:
        raise ValueError("Check book and request count")
    r = np.random.default_rng(128702 + book)
    order = r.permutation(count)
    methods = [r.permutation(len(ARMS)) for _ in range(count)]
    for t in (0, 1):
        for i in order[:: 1 - 2 * t]:
            yield t, int(i), [ARMS[j] for j in methods[i][:: 1 - 2 * t]]


@dataclass(frozen=True)
class Quote:
    ids: np.ndarray
    values: np.ndarray
    seconds: float
    encode: float
    form: float
    search: float
    opened: int
    count: int
    score_set: int
    score_order: int

    def times(self):
        return {key: value for key, value in self.__dict__.items() if key not in ("ids", "values")}

    def match(self, other):
        if not (
            np.array_equal(self.ids, other.ids) and self.values.tobytes() == other.values.tobytes()
        ):
            raise ArithmeticError("Finite score or top address changed")


class Questions:
    def __init__(self, path):
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.cls = self.tok.token_to_id("[CLS]")
        self.sep = self.tok.token_to_id("[SEP]")
        self.tok.no_padding()
        self.tok.no_truncation()
        self.path = path
        self.model = None

    def load(self):
        import torch
        from transformers import AutoModel

        torch.set_num_threads(1)
        self.torch = torch
        model = AutoModel.from_pretrained(
            self.path, local_files_only=True, attn_implementation="eager"
        ).eval()
        self.value = model.encoder.layer[-1].attention.self.value
        model.encoder.layer = model.encoder.layer[:-1]
        model.config.num_hidden_layers = len(model.encoder.layer)
        model.pooler = None
        self.model = model
        return sum(
            p.numel() * p.element_size() for z in (self.value, model) for p in z.parameters()
        )

    def encode(self, text):
        ids = np.asarray(self.tok.encode(text, add_special_tokens=False).ids, dtype=np.int64)
        if not 1 <= len(ids) <= 256:
            raise ValueError("Use 1 through 256 question WordPieces")
        return ids

    def project(self, ids):
        if self.model is None:
            raise ValueError("Load the contextual encoder for this method")
        torch = self.torch
        with torch.inference_mode():
            parts = []
            for j in range(0, len(ids), 96):
                codes = torch.tensor(
                    [self.cls, *ids[j : j + 96].tolist(), self.sep], dtype=torch.long
                )[None, :]
                h = self.model(
                    input_ids=codes, attention_mask=torch.ones_like(codes)
                ).last_hidden_state
                parts.append(self.value(h)[0, 1:-1].numpy())
            return np.concatenate(parts).astype("<f2")


@dataclass(frozen=True)
class Values:
    df: np.ndarray
    bias: np.ndarray
    coef: np.ndarray
    idf = Packet.idf


class Memory:
    # Preserve the frozen finite input construction without the separate audit index.
    form = Live.form

    def __init__(self, shared, packet):
        if packet.binding != shared.digest():
            raise ValueError("Wrong lookup table")
        post = Posts.from_packet(packet)
        self.fast = index(post.hist)
        self.vocab = shared.table
        self.t = float(np.sqrt(shared.width) / 2)
        self.p = Values(packet.df, packet.bias, packet.coef)
        self.table = np.ascontiguousarray(shared.table[post.ids], np.float64)
        self.transform = np.ascontiguousarray(shared.query[:, : packet.coef.shape[1]], np.float64)
        self.freq = post.counts / float(post.counts.sum())
        self.scale = packet.lam / self.t
        self.pairs = post.hist.nnz

    def footprint(self):
        count = self.fast.bytes()
        arrays = sum(
            z.nbytes
            for z in (
                self.table,
                self.transform,
                self.freq,
                self.scale,
                self.p.coef,
                self.p.bias,
                self.p.df,
            )
        )
        return {
            "counts": count,
            "arrays": arrays,
            "ready": arrays + count,
            "terms": len(self.table),
            "pairs": self.pairs,
            "passages": len(self.p.bias),
        }

    def serve(self, questions, text, mode, method):
        if mode not in MODES or method not in SEARCH:
            raise ValueError("Unknown reader path")
        start = perf_counter_ns()
        ids = questions.encode(text)
        v = questions.project(ids) if mode == "context" else self.vocab[ids]
        middle = perf_counter_ns()
        req = self.form(v, ids)
        boundary = perf_counter_ns()
        r = self.fast.answer(*req.arrays(), 8, RULES[method], False)
        ids, values = r["ids"], r["values"]
        end = perf_counter_ns()
        return Quote(
            ids,
            values,
            (end - start) * 1e-9,
            (middle - start) * 1e-9,
            (boundary - middle) * 1e-9,
            (end - boundary) * 1e-9,
            r["opened"],
            len(self.p.bias),
            int(r["set"]),
            int(r["order"]),
        )


class Lexical(BM):
    def serve(self, text):
        start = perf_counter_ns()
        score = self.single(text)
        middle = perf_counter_ns()
        # Stable ties without sorting all paragraphs.
        cutoff = np.partition(score, len(score) - 8)[len(score) - 8]
        strict = np.flatnonzero(score > cutoff)
        best = np.concatenate((strict, np.flatnonzero(score == cutoff)[: 8 - len(strict)]))
        ids = best[np.lexsort((best, -score[best]))]
        values = score[ids]
        end = perf_counter_ns()
        return Quote(
            ids,
            values,
            (end - start) * 1e-9,
            0.0,
            (middle - start) * 1e-9,
            (end - middle) * 1e-9,
            len(score),
            len(score),
            -1,
            -1,
        )
