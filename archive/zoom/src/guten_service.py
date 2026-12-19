"""Live, open-book question service. No query cache or precomputed neural reply is accepted."""

import hashlib
from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np

from .guten import Shelf, check, nested
from .guten_clauses import all_cells
from .guten_clauses import inputs as geometry
from .guten_delivery import deliver, verify
from .guten_encoder import encode
from .guten_joint import evaluate
from .guten_rank import pack, rank
from .guten_session import ALL, BASE, DYNAMIC, READERS, Session, observe, ordinary, prior
from .guten_terms import solve


@dataclass(frozen=True)
class Index:
    shelf: Shelf
    library: tuple
    vectors: dict

    @classmethod
    def open(cls, passages, vectors):
        shelf = Shelf.build(passages)
        check(set(vectors) == {"child", "passage"})
        for k, size in (("child", len(shelf.lo)), ("passage", len(passages))):
            a = vectors[k]
            check(a.shape == (size, 384) and a.dtype == np.float16 and np.isfinite(a).all())
        return cls(shelf, geometry(shelf), vectors)

    def initial(self, questions, query):
        dictionary = self.library[1]
        z = {}
        a, p, _ = zip(*(solve(dictionary.inputs(q)) for q in questions), strict=True)
        z["word"], z["alone"] = np.stack(a, axis=1)
        z["peak"], z["locus"] = np.stack(p, axis=1)
        z["bm25"], z["small"] = (
            np.stack(v)
            for v in zip(*(dictionary.lexical(q, self.shelf) for q in questions), strict=True)
        )
        # Optional coarse rank diagnostics are not input features. Omit their evaluation.
        for k in ("grid96", "grid16", "grid4"):
            z[k] = z["bm25"]
        scores = rank(self.shelf, z, {**self.vectors, "question": query})
        for k in ("grid96", "grid16", "grid4"):
            del scores.scores[k]
        return pack(scores, self.shelf, z)

    def size(self):
        shelf = self.shelf
        return dict(
            text=sum(len(s.encode("utf-8")) for s in shelf.chunks),
            vectors=sum(a.nbytes for a in self.vectors.values()),
            library=self.library[0].bytes,
            dictionary=self.library[1].bytes,
            offsets=sum(a.nbytes for a in vars(shelf).values() if isinstance(a, np.ndarray)),
        )


@dataclass(frozen=True)
class Components:
    question: object
    reader: object
    models: object
    delta: int


def signature(payload):
    h = hashlib.sha256()
    for views in payload:
        for pieces in views:
            h.update(len(pieces).to_bytes(4, "little"))
            for j, a, b, s in pieces:
                h.update(np.asarray((j, a, b, len(s)), "<i8").tobytes())
                h.update(s)
    return h.hexdigest()


@dataclass
class Reply:
    stats: dict
    inputs: dict
    proof: Session | None

    def audit(self, model_inputs):
        stats = self.stats
        v = self.inputs
        k = stats["method"]
        n = stats["questions"]
        check(v["work"].shape == (n, 32, 2) and v["history"].shape == (n, 32))
        check(v["starts"].shape == v["gain"].shape == (n, 3))
        check(nested(v["starts"], model_inputs.shelf.n).all())
        seen = v["history"] > 0
        check(((v["work"] > 0) == seen[..., None]).all())
        check((v["gain"] >= 0).all() and (v["history"] >= 0).all())
        check(stats["tokens"] <= stats["padded"] and stats["pairs"] <= stats["calls"])
        check(stats["pairs"] == seen.sum() and stats["rounds"] == v["history"].max())
        check(
            stats["tokens"] == v["work"][:, :, 0].sum()
            and stats["calls"] == v["work"][:, :, 1].sum()
        )
        check(stats["rounds"] <= stats["batches"] and stats["seconds"] > 0)
        if k not in DYNAMIC:
            count = (
                32
                if k == ALL
                else 0
                if k == "initial"
                else int(k.removeprefix("read").removeprefix("prior"))
            )
            check((seen.sum(1) == count).all())


FIELDS = (
    "pairs",
    "calls",
    "split",
    "batches",
    "tokens",
    "padded",
    "prepare",
    "model",
    "other",
    "seconds",
)


def serve(method, components, index, questions):
    check(method in READERS)
    t0 = clock()
    query, enc = encode(components.question, questions, request=True)
    t1 = clock()
    plan = index.initial(questions, query)
    t2 = clock()
    models = components.models
    shelf = index.shelf
    lib = index.library
    q = len(questions)
    log = []
    spent = np.zeros((q, 32, 2), "i4")
    order = np.zeros((q, 32), "i2")
    fit = 0.0
    selected = 0.0

    def read(i, j):
        check(len(i) > 0 and not order[i, j].any() and len(set(zip(i, j, strict=True))) == len(i))
        asks = [questions[r] for r in i]
        ids = plan["ids"][i, j, None]
        data, info = evaluate(components.reader, shelf, asks, ids, "reader")
        log.append(info)
        check(info["pairs"] == len(i))
        spent[i, j] = data["reader_work"][:, 0]
        order[i, j] = len(log)
        return data

    session = None
    if method in BASE:
        if method == "initial":
            response = None
        else:
            response = read(*all_cells((q, int(method[4:]))))
        start = clock()
        views = ordinary(models, lib, questions, plan, shelf.n, method, response)
        fit += clock() - start
        solves = q
    else:
        start = clock()
        score = prior(models, plan)
        session = Session.begin(method, plan, shelf.n, score, components.delta)
        fit += clock() - start
        while True:
            start = clock()
            i, j = session.choose()
            selected += clock() - start
            if len(i) == 0:
                break
            reply = read(i, j)
            start = clock()
            args = observe(models, lib, questions, plan, i, j, reply)
            session.add(i, j, *args)
            fit += clock() - start
            if method not in DYNAMIC:
                break
        start = clock()
        views = session.complete(models, lib, questions, plan)
        fit += clock() - start
        check(np.array_equal(session.history, order))
        solves = int(session.progress.sum())
    t3 = clock()
    x = np.stack([a.x for a in views]).astype("i4")
    output = deliver(shelf, x)
    t4 = clock()
    # Numeric receipts and independent verification start after the entire delivery.
    lengths = verify(shelf, x, output)
    calls = {k: sum(r[k] for r in log) for k in FIELDS}
    calls["joint"] = calls.pop("seconds")
    stats = dict(
        method=method,
        questions=q,
        seconds=t4 - t0,
        encode=t1 - t0,
        search=t2 - t1,
        read=t3 - t2,
        format=t4 - t3,
        question_tokens=enc["pieces"],
        question_padded=enc["padded"],
        rounds=len(log),
        compute=fit,
        decide=selected,
        solves=solves,
        **calls,
        output=signature(output),
        **lengths,
    )
    result = Reply(
        stats,
        dict(
            starts=x,
            gain=np.stack([a.gain for a in views]),
            history=order,
            work=spent,
            ids=plan["ids"].astype("i4"),
        ),
        session,
    )
    result.audit(index)
    return result


def compare(replies):
    check(set(replies) == set(READERS))
    base = replies[ALL]
    check(all(np.array_equal(v.inputs["ids"], base.inputs["ids"]) for v in replies.values()))
    return [dict(method=k, **replies[k].proof.audit(base.proof)) for k in DYNAMIC]
