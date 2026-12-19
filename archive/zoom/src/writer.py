"""Compile reusable, source-verifiable views from an ordinary UTF-8 document."""

import json
from dataclasses import asdict

import numpy as np

from .accounts import Account, field
from .accounts import features as sentence_features
from .cores import identify, plan
from .data import OUT
from .excerpts import Aim, ribbon
from .record import Record, digest
from .scope import Scope, cues
from .word_graph import context

CAPS = (48, 144)
HOME = OUT / "writer"


def goals():
    # The direct comparison is deliberately given exactly the same objectives.
    cfg = json.loads((OUT / "phrase-graph.json").read_bytes())["2"]
    return [Aim(**cfg[k]) for k in ("tiny", "short")]


def tiers(lengths, first, second):
    ends = np.cumsum(lengths)
    sid = np.repeat(np.arange(len(lengths)), lengths)
    if not set(first) <= set(second):
        raise ValueError("The second view must include all early evidence")
    level = np.full(len(sid), 3, int)
    level[np.isin(sid, np.unique(sid[second]))] = 2
    level[second] = 1
    level[first] = 0
    return level, sid, ends


def increments(level, sid, j, u, g):
    """Credit of new words grouped by their original sentence, conditional on earlier words."""
    i = np.flatnonzero(level == j)
    if not len(i):
        return []
    group = np.cumsum(np.r_[False, np.diff(sid[i]) != 0])
    sizes = np.bincount(group)
    local = np.full(len(level), -1, int)
    local[i] = group
    base = np.bincount(group, weights=u[i])
    pair = np.zeros(len(base) - 1)
    for k in np.flatnonzero((np.maximum(level[1:], level[:-1]) == j) & (g != 0)):
        a, b = local[k : k + 2]
        if a == b or a < 0 or b < 0:
            base[max(a, b)] += g[k]
        else:
            assert b == a + 1
            pair[a] += g[k]
    value = field(sizes, base, pair)
    return list(zip(map(float, value), np.split(i, sizes.cumsum()[:-1]), strict=True))


def release(lengths, views, forecasts):
    """Within a tier tied groups always appear together, subject to finite rounding."""
    level, sid, ends = tiers(lengths, *views)
    rank = np.zeros(len(sid), int)
    index = 0
    breaks = []
    for j in range(4):
        u, g = forecasts[int(j > 0)]
        options = increments(level, sid, j, u, g)
        options.sort(key=lambda t: -t[0])
        last = None
        for p, ids in options:
            v = round(p, 10)
            if v != last:
                index += 1
                last = v
            rank[ids] = index
        breaks.append(index)
    return rank.tolist(), breaks, ends.tolist()


def assemble(doc, score, title, extended=False, arm="graph"):
    aims = goals()
    terms = doc.body.split()
    markers = cues(terms, extended)
    scope = Scope.from_cues(markers, doc.words, shoulders=2 if extended else 0)
    if score.shape != (len(terms), 2, 4):
        raise ValueError("Expected one pair of predictions per word")
    old = [v[0] for v in ribbon(score, aims, CAPS)]
    plans = []
    anchors = []
    view = []
    for j, (cfg, cap) in enumerate(zip(aims, CAPS, strict=True)):
        u, g = cfg.scores(score[:, j])
        core = identify(doc.words, old[j], u, g, 3)
        decision = plan(
            scope,
            core,
            u,
            g,
            cap,
            cfg.runs,
            cfg.least,
            cfg.fee,
            cfg.target,
            required=view[-1] if j else (),
        )
        view.append(decision.ids)
        anchors.append(dict(phrases=core, retained=decision.cores))
        plans.append((u - cfg.fee, g + cfg.fee))
    rank, breaks, ends = release(doc.words, view, plans)
    return Record(
        doc.body,
        title,
        rank,
        breaks,
        ends,
        np.flatnonzero(markers).tolist(),
        dict(
            edition=digest(doc.body.encode()),
            model=arm,
            extended=extended,
            constraints=[asdict(c) for c in aims],
            anchors=anchors,
        ),
    )


class Writer:
    """The neural encoder is needed only for a new document or revision."""

    def __init__(self, model="graph", threads=2):
        import torch
        from catboost import CatBoostRegressor
        from safetensors.torch import load_file

        from experiments.literary_bert import Encoder
        from experiments.phrase_learn import Credit

        if model not in ("graph", "direct") or threads < 1:
            raise ValueError("Check model and thread count")
        torch.set_num_threads(threads)
        self.model = model
        self.net = Encoder()
        self.head = Credit()
        self.head.load_state_dict(load_file(HOME / f"word-{model}.safetensors"))
        self.head.eval()
        self.sentence = []
        for k in ["tiny", "short"]:
            m = CatBoostRegressor().load_model(str(HOME / f"head-{k}.cbm"))
            self.sentence.append((m, np.load(HOME / f"scale-{k}.npy")))

    def inputs(self, doc):
        from experiments.phrase_data import features
        from experiments.phrase_encode import blocks, prepare

        terms = doc.body.split()
        ends = doc.words.cumsum()
        s = sentence_features(doc)
        p = np.stack([m.predict(s, thread_count=1) * q for m, q in self.sentence], 1)
        raw = features(terms, ends, s, p)
        work, n = blocks(self.net, [dict(terms=terms, ends=ends)], 224)
        state = np.zeros((n, 384), "f2")
        head = np.zeros((n, 64), "f2")
        adj = np.zeros((n, 8), "i")
        mass = np.zeros((n, 8), "f2")
        order = np.argsort([len(w[0]) for w in work], kind="stable")
        for t in range(0, len(order), 24):
            ix = order[t : t + 24]
            sel, z, h, indices, weights = prepare(self.net, [work[i] for i in ix])
            state[sel] = z
            head[sel] = h
            adj[sel] = indices
            mass[sel] = weights
        if self.model == "graph":
            extra, _ = context(terms, adj, mass, raw, head)
        else:
            extra = np.zeros((n, 141), "f")
        return np.column_stack([raw, head, extra, state]).astype("f2").astype("f")

    def predict(self, doc):
        import torch

        x = self.inputs(doc)
        with torch.inference_mode():
            active = torch.ones((1, len(x)), dtype=torch.bool)
            z = self.head(torch.from_numpy(x)[None], active).sigmoid()[0].numpy()
        mult = np.maximum(1.0, x[:, 37:38])
        z[:, :, 0] *= mult
        z[:, :, 3] *= mult
        return z

    def build(self, source, title="", extended=False):
        doc = Account.parse(source)
        return assemble(doc, self.predict(doc), title, extended, self.model)
