"""Learned concept survival and a nested extractive reader."""

import re
from collections import Counter

import numpy as np
from rapidfuzz.distance import LCSseq
from scipy import sparse

BUDGETS = (48, 112, 224)
W = re.compile(r"[a-z0-9]+")
STOP = set(
    "the of and to in a is we for that an are on with by this from or as it be our at which these have their such not can more are its than using has two however but they if also both existing where been at all how many was any may when each other most do et al of into let given consider only then first between over there shows under use used different same some through show well where such those no one new our its does can what across".split()
)
CUES = [
    "we",
    "propose",
    "introduce",
    "present",
    "paper",
    "novel",
    "show",
    "outperform",
    "demonstrate",
    "theoret",
    "contribution",
    "approach",
    "method",
    "model",
    "results",
    "achieve",
    "experiment",
    "address",
    "framework",
    "problem",
    "challenge",
    "study",
    "improve",
    "performance",
    "however",
    "recent",
    "prior",
    "example",
    "thus",
    "algorithm",
    "figure",
    "table",
    "theorem",
    "proof",
    "lemma",
    "appendix",
    "related work",
    "conclusion",
    "in this",
    "et al",
    "202",
    "dataset",
    "significant",
    "state of the art",
    "empiric",
    "optimal",
    "efficient",
    "predict",
    "first",
]


def tokens(x):
    return W.findall(x.lower())


def overlap(a, b):
    if not a or not b:
        return (0.0, 0.0, 0.0)
    match = sum((Counter(a) & Counter(b)).values())
    bi = sum((Counter(zip(a, a[1:], strict=False)) & Counter(zip(b, b[1:], strict=False))).values())
    lcs = LCSseq.similarity(a, b)
    return (
        2 * match / (len(a) + len(b)),
        2 * bi / max(1, len(a) + len(b) - 2),
        2 * lcs / (len(a) + len(b)),
    )


def document_features(sentences, title):
    lens = np.array([len(t.split()) for t in sentences])
    seq = [tokens(t) for t in sentences]
    vocab = {}
    ii, jj = [], []
    for i, words in enumerate(seq):
        for s in words:
            ii.append(i)
            jj.append(vocab.setdefault(s, len(vocab)))
    count = sparse.csr_matrix((np.ones(len(ii), "f"), (ii, jj)), shape=(len(seq), len(vocab)))
    one = count.copy()
    one.data[:] = 1.0
    n = len(seq)
    df = one.sum(0).A1
    tf = count.sum(0).A1
    idf = np.log((n + 1) / (df + 1))
    common = np.array([w in STOP or len(w) < 2 or w.isnumeric() for w in vocab])
    tset = Counter(tokens(title))
    titlecount = np.array([tset[w] for w in vocab], dtype="f")
    first = np.full(len(vocab), n)
    last = np.zeros(len(vocab))
    np.minimum.at(first, jj, ii)
    np.maximum.at(last, jj, ii)

    def rownorm(x):
        return sparse.diags(1.0 / np.sqrt(x.multiply(x).sum(1).A1.clip(min=1e-8))) @ x

    raw = rownorm(count.multiply(idf * (~common)))
    title_vector = titlecount * idf * (~common)
    title_vector /= np.maximum(np.linalg.norm(title_vector), 1e-6)
    title_sim = raw @ title_vector
    sim = (raw @ raw.T).toarray()
    graph = sim.copy()
    np.fill_diagonal(graph, 0)
    central = graph.sum(1)
    trans = graph / central.clip(min=1e-7)[:, None]
    lex = np.ones(n) / n
    for _ in range(16):
        lex = (1 - 0.85) / n + 0.85 * (lex @ trans)
    pos = np.arange(n)
    num = np.array([len(x) for x in seq])
    cues = np.array([[float(w in t.lower()) for w in CUES] for t in sentences])
    cue = cues[:, 0] + cues[:, 1:10].sum(axis=1)

    def window(x, radius=2):
        return np.convolve(x, np.ones(radius * 2 + 1) / (radius * 2 + 1), mode="full")[
            radius : radius + len(x)
        ]

    feats = [
        pos,
        pos / n,
        n - pos,
        lens,
        num,
        num / lens,
        central,
        lex,
        window(lex),
        title_sim,
        window(title_sim),
        window(cue),
        sim[:, :5].sum(1),
        sim[:, -10:].sum(1),
        np.r_[0, np.diag(sim, k=1)],
        np.r_[np.diag(sim, k=1), 0],
    ]
    for weight in [
        titlecount * (~common),
        common,
        idf * (~common),
        tf * (~common),
        df * (~common),
        (first < 10) * (~common),
    ]:
        feats.extend([one @ weight, (one @ weight) / lens])
    for pattern in [
        r"\d",
        r"\(",
        r"\b[A-Z]{2,}",
        r"[.;:,]",
        r"[a-z]+-[a-z]+",
        r"[%+=]",
        r"^(?:we |in this |our )",
        r"^(this |the |our |we )",
    ]:
        feats.append(
            np.array(
                [len(re.findall(pattern, x if pattern[0] != "^" else x.lower())) for x in sentences]
            )
        )
    sf = np.column_stack([*feats, cues]).astype("f")
    tf_features = [
        df,
        tf,
        tf / df,
        df / n,
        tf / n,
        first,
        first / n,
        last / n,
        common,
        titlecount,
        [len(w) for w in vocab],
        [w.isnumeric() for w in vocab],
        [w.endswith("s") for w in vocab],
        [w.endswith("ing") for w in vocab],
    ]
    for s in [
        pos < 3,
        pos < 10,
        pos < n * 0.2,
        pos >= n * 0.85,
        cue,
        cues[:, 0],
        title_sim,
        lex * n,
    ]:
        v = one.T @ s
        tf_features.extend([v, v / df])
    wf = np.column_stack(tf_features).astype("f")
    return dict(
        seq=seq,
        lens=lens,
        words=list(vocab),
        word_x=wf,
        sent_x=sf,
        sim=sim,
        lex=lex,
        title=title_sim,
        mat=count,
    )


def training_targets(f, targets):
    y = np.zeros((len(f["seq"]), 3), "f")
    w = np.zeros((len(f["words"]), 3), "f")
    for j, t in enumerate(targets):
        v = tokens(t)
        counts = Counter(v)
        w[:, j] = [int(counts[s] > 0) for s in f["words"]]
        for i, s in enumerate(f["seq"]):
            a, b, c = overlap(s, v)
            # Normalize single-sentence LCS for length without using any held-out target.
            y[i, j] = (0.4 * a + 0.2 * b + 0.4 * c) * (len(s) + len(v)) / (2 * (len(s) + 5) ** 0.77)
    return y, w


def normal(s):
    return s / np.maximum(np.mean(s), 1e-10)


def gain_matrix(count, decay):
    mat = count.copy()
    d = decay[mat.indices]
    mat.data = (1 - d**mat.data) / (1 - d)
    return mat


def rank_levels(
    f,
    method="flow",
    budgets=BUDGETS,
    independent=False,
    brief=True,
    mix=0.6,
    gamma=0.84,
    strength=1.0,
    order="source",
):
    lens = f["lens"]
    n = len(lens)
    paths = []
    selected = []
    used = np.zeros(n, bool)
    counts = np.zeros(len(f["words"]))
    for level, cap in enumerate(budgets):
        if independent:
            selected = []
            used[:] = False
            counts[:] = 0
        if cap < lens[used].sum():
            raise ValueError("Non-monotone budget")
        if method in ["flow", "direct", "supervised", "linear", "vocab", "fit_mmr"]:
            u = f["pred"][:, level].clip(0.0001)
            w = f["salience"][:, level].astype("d")
            d = np.clip((0.04 + 0.86 * w) ** strength, 0.000001, 0.99999)
            g = gain_matrix(f["mat"], d)
            s = normal(u * (lens + 5) ** 0.77)
            gain_factor = 1 / max((g @ w).mean(), 1e-10)
            remains = w * d**counts
        while True:
            available = (lens <= cap - lens[used].sum()) & ~used
            if not np.any(available):
                break
            if method == "lead":
                values = -np.arange(n, dtype="f")
            elif method == "lexrank":
                values = f["lex"]
            elif method == "title":
                values = f["title"]
            elif method in ["mmr", "fit_mmr"]:
                rel = (
                    f["title"] + f["lex"] / f["lex"].max() * 0.35
                    if method == "mmr"
                    else u / u.max()
                )
                div = f["sim"][:, used].max(axis=1) if used.any() else 0
                values = rel - 0.45 * div
            elif method == "supervised":
                values = s / lens**gamma
            elif method == "linear":
                values = (mix * s + (1 - mix) * (g @ w) * gain_factor) / lens**gamma
            elif method in ["direct", "vocab", "flow"]:
                residual = w * d**counts if method == "direct" else remains
                frac = 0 if method == "vocab" else mix
                values = (frac * s + (1 - frac) * (g @ residual) * gain_factor) / lens**gamma
            else:
                raise ValueError(method)
            winner = int(np.argmax(np.where(available, values, -np.inf)))
            used[winner] = True
            selected.append(winner)
            mat = f["mat"]
            ids = slice(mat.indptr[winner], mat.indptr[winner + 1])
            ix = mat.indices[ids]
            v = mat.data[ids]
            if method in ("flow", "vocab"):
                # Exact endpoint of the diagonal survival ODE over this whole sentence.
                remains[ix] *= np.exp(np.log(d[ix]) * v)
            counts[ix] += v
            if brief and level == 0:
                break
        paths.append(sorted(selected) if order == "source" else selected.copy())
    return paths


def render(sentences, paths):
    return [" ".join(sentences[i] for i in p) for p in paths]
