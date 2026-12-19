"""A live reader with a reusable pointer, cropped calls, and an independent direct control."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from . import aperture, ribbon
from .address_kernel import kernel
from .competition import Competition
from .data import OUT
from .index import features, pack, sorted_prior, terms
from .library import restore, serialize
from .pointer import votes
from .windows import positive


def write(folder, net, head, docs, bits=8):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    bank = aperture.encode(net, head, docs, "doc", batch=24)
    serialize(docs, None, folder / "index.vzm", codes=pack(bank.pooled))
    aperture.save(bank, folder / "tokens.npz", bits)
    return sum((folder / name).stat().st_size for name in ["index.vzm", "tokens.npz"])


@dataclass
class Reply:
    answer: str
    passage: int
    left: int
    right: int
    visits: int
    tokens: int
    level: str
    rank: int


def complete(question, words, index, rank):
    n = min(len(words), 381 - len(question))
    if n <= 0:
        raise ValueError("Question is too long to open a source passage")
    v = np.empty(3 + len(question) + n, dtype="i")
    v[0] = 101
    v[1 : len(question) + 1] = question
    v[len(question) + 1] = 102
    v[len(question) + 2 : -1] = words[:n]
    v[-1] = 102
    ty = (np.arange(len(v)) >= len(question) + 2).astype("i")
    return v, ty, [(len(question) + 2, len(v) - 1, rank, 0)]


def probe(
    question,
    docs,
    prior,
    features,
    logs,
    limit,
    method="optimal",
    widths=None,
    price=0.0,
    mass=None,
    shoulder=10,
    weight=0.5,
    sharp=1.0,
    temperature=1.5,
    depth=4,
):
    score = (prior + weight * features[:, 2]) * sharp
    order = np.argsort(-score, kind="stable")[:depth]
    ps = ribbon.posteriors([logs[k] for k in order], temperature=temperature)
    extra = {} if widths is None else dict(widths=widths)
    parts = ribbon.plan(
        ps,
        score[order],
        limit=min(limit, 382 - len(question)),
        method=method,
        price=price,
        mass=mass,
        shoulder=shoulder,
        **extra,
    )
    ids, ty, ranges = ribbon.encode(question, [docs[j] for j in order], parts)
    spans = [(a, b, int(order[k]), off) for a, b, k, off in ranges]
    return (ids, ty, spans), float(sum(r.mass for r in parts) * positive(score)[order].sum())


def accept(z, prob, signal, threshold):
    value = z[:, 3]
    null = z[:, 4]
    raw = value - 0.5 * null
    if signal == "raw":
        gate = raw
    elif signal == "null":
        gate = value - null
    elif signal == "margin":
        gate = raw + 0.5 * np.clip(z[:, 5], 0.0, 5.0)
    elif signal == "mass":
        gate = raw + 3.0 * np.log(np.clip(prob, 0.01, 1.0))
    else:
        raise ValueError("Invalid signal")
    return gate >= threshold


def answer(net, work, batch):
    if not work:
        return np.zeros((0, 6), "f")
    lengths = np.array([len(p[0]) for p in work])
    order = np.argsort(lengths, kind="stable")
    result = np.zeros((len(work), 6), "f")
    for start in range(0, len(order), batch):
        sel = order[start : start + batch]
        width = math.ceil(lengths[sel[-1]] / 8) * 8
        data = np.zeros((len(sel), width), dtype="i")
        types = np.zeros_like(data)
        regions = []
        for k, r in enumerate(sel):
            data[k, : lengths[r]], types[k, : lengths[r]] = work[r][:2]
            regions.extend((k, *part) for part in work[r][2])
        out = net.predict(data, types)
        result[sel] = kernel().decode(out, np.array(regions, dtype="i"), 30)
    return result


class Reader:
    def __init__(self, home, encoder, model, head, formula=None):
        self.home = Path(home)
        self.pages, self.bm, self.dense = restore(self.home / "index.vzm")
        self.docs = aperture.restore(self.home / "tokens.npz")
        if not np.array_equal(self.docs.pooled, self.dense):
            raise ValueError("Encoder and stored addresses disagree")
        self.encoder = encoder
        self.model = model
        self.head = head
        self.rank = CatBoostClassifier().load_model(str(OUT / "prior.cbm"))
        self.direct = json.loads((OUT / "bounded.json").read_text())
        self.rules = formula or dict(weight=0.5, bonus=0.0)

    def retrieve(self, requests, use):
        q = aperture.encode(self.encoder, self.head if use else None, requests, "query")
        lexical = self.bm.score(requests)
        pool, x = features(
            q.pooled @ self.dense.T,
            lexical,
            self.bm.length,
            np.array([len(terms(z)) for z in requests]),
        )
        order, prior = sorted_prior(self.rank, x)
        if len(order[0]) < 8:
            raise ValueError("The study uses at least eight source paragraphs")
        return q, np.take_along_axis(pool, order[:, :8], axis=1), prior[:, :8]

    def read(self, requests, settings, batch=32, ticks=None):
        if not requests:
            return []

        def stage(name):
            if ticks:
                ticks(name)

        m = len(requests)
        exit_at = settings.get("exit_at", 0.0)
        gain = settings.get("gain", 0.0)
        use_probe = "probe" in settings
        use_crop = "crop" in settings
        match = Competition(**settings["competition"]) if "competition" in settings else None
        if match and (use_probe or exit_at or gain or settings.get("only", False)):
            raise ValueError("A competing answer supplies its own exit and reordering rules")
        use = (
            match is not None
            or exit_at < 0
            or use_probe
            or use_crop
            or gain != 0
            or settings.get("only", False)
        )
        if use and (self.head is None or self.docs.code is None):
            raise ValueError("Missing address head")
        q, ids, prior = self.retrieve(requests, use)
        stage("retrieve")
        response = np.zeros((m, 3), int)
        counts = np.zeros(m, int)
        tokens = np.zeros(m, int)
        level = np.full(m, "reader", dtype="<U12")
        active = np.arange(m)
        best = np.full(m, -np.inf)
        if use:
            raw, log = aperture.predict(self.head, q, self.docs, ids, full=use_probe or use_crop)
            if match:
                upper, known = match.proposals(prior, raw[:, :, 2], raw[:, :, 3])
                chosen = known.argmax(1)
                best = known[active, chosen]
                stop = best >= upper.max(1)
                if "fixed_verify" in settings:
                    stop[:] = False
                level[:] = "pointer"
            else:
                chosen, conf = votes(prior, raw, **self.rules)
                stop = conf[:, 0] >= exit_at if exit_at < 0 else np.zeros(m, bool)
            if settings.get("only"):
                stop[:] = True
            response[:, 0] = chosen
            response[:, 1:] = raw[active, chosen, :2].astype(int)
            level[stop] = "pointer"
            active = active[~stop]
            stage("pointer")
        if use_probe and len(active):
            work = []
            v = []
            for i in active:
                job, p = probe(
                    q.ids(i),
                    [self.docs.ids(k) for k in ids[i]],
                    prior[i],
                    raw[i],
                    log[i * 8 : (i + 1) * 8],
                    **settings["probe"],
                )
                work.append(job)
                v.append(p)
                tokens[i] += len(job[0])
                counts[i] += 1
            stage("packing")
            result = answer(self.model, work, batch)
            used = accept(result, np.array(v), settings["signal"], settings["threshold"])
            response[active[used]] = result[used, :3].astype(int)
            level[active[used]] = "probe"
            active = active[~used]
            stage("probe")
        key = settings.get("defer", "two-1.7")
        if match:
            cfg = dict(kind="compete", maxdepth=settings.get("fixed_verify", 8))
        elif key.startswith("fixed"):
            cfg = dict(kind="fixed", maxdepth=int(key[-1]))
        else:
            cfg = self.direct[key]
        kind = cfg["kind"]
        depth = cfg.get("maxdepth", 8)
        if match:
            rank_prior = upper
            order = np.argsort(-rank_prior, axis=1, kind="stable")
        elif gain:
            rank_prior = prior + gain * raw[:, :, 2]
            order = np.argsort(-rank_prior, axis=1, kind="stable")
        else:
            rank_prior = prior
            order = np.broadcast_to(np.arange(8), ids.shape)
        b = np.take_along_axis(rank_prior, order, axis=1)
        schedule = (
            [depth]
            if kind == "fixed" or "fixed_verify" in settings
            else list(settings.get("schedule", range(1, depth + 1)))
        )
        if (
            not 1 <= depth <= 8
            or not schedule
            or schedule != sorted(set(schedule))
            or schedule[-1] != depth
        ):
            raise ValueError("Invalid depth schedule")
        if kind == "dual" and schedule != list(range(1, depth + 1)):
            raise ValueError("Direct dual stopping requires singleton steps")
        lo = 0
        for hi in schedule:
            if not len(active):
                break
            work = []
            for i in active:
                for j in order[i, lo:hi]:
                    if use_crop:
                        item = ribbon.cropped(
                            q.ids(i),
                            self.docs.ids(ids[i, j]),
                            j,
                            log[i * 8 + j],
                            **settings["crop"],
                        )
                    else:
                        item = complete(q.ids(i), self.docs.ids(ids[i, j]), ids[i, j], j)
                    work.append(item)
                    counts[i] += 1
                    tokens[i] += len(item[0])
            z = answer(self.model, work, batch).reshape(len(active), hi - lo, 6)
            score = z[:, :, 3].astype("d")
            null = z[:, :, 4].astype("d")
            margin = score - 0.5 * null
            if kind == "compete":
                value = b[active, lo:hi] + match.loss(score, null)
            elif kind == "two":
                s = (score - cfg["null"] * null - cfg["center"]) * cfg["scale"]
                value = b[active, lo:hi] + np.maximum(-cfg["limit"], -np.logaddexp(0.0, -s))
            elif kind in ("dual", "fixed", "gap"):
                value = b[active, lo:hi] + 1.5 * margin
            else:
                raise ValueError(kind)
            w = value.argmax(1)
            ii = np.arange(len(active))
            improve = value[ii, w] > best[active]
            level[active[improve]] = "reader"
            best[active] = np.maximum(best[active], value[ii, w])
            response[active[improve]] = z[ii, w, :3][improve].astype(int)
            if hi >= depth:
                break
            if kind in ("two", "compete"):
                done = best[active] >= b[active, hi]
            else:
                done = b[active, 0] - b[active, 1] >= cfg["gap"]
                if kind == "dual":
                    done |= margin.max(1) >= cfg["conf"]
            lo = hi
            active = active[~done]
        stage("reader")
        out = []
        for i, (j, start, end) in enumerate(response):
            doc = int(ids[i, j])
            a, c = self.docs.coordinates(doc, start, end)
            text = self.pages[doc]
            while a < c and text[a].isspace():
                a += 1
            while c > a and text[c - 1].isspace():
                c -= 1
            out.append(
                Reply(
                    text[a:c], doc, a, c, int(counts[i]), int(tokens[i]), str(level[i]), int(j + 1)
                )
            )
        stage("format")
        return out
