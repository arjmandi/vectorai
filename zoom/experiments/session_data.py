"""Comparable overviews and excerpts. Output tables have measurements, not document text."""

import json
from dataclasses import dataclass

import numpy as np

from src.data import OUT, RESULTS
from src.headline import clip
from src.reveal_view import Plan, runs
from src.scope import Scope, cues

from .accounts_data import CAPS, HOME, LEVELS, books, refs
from .accounts_metrics import normalize, rouge
from .common import write
from .draft_fit import drafts
from .phrase_policy import aims, estimates, settings

CHOICE = OUT / "reveal.json"
REFERENCE = ("direct_same", "graph_strict", "graph_all2", "graph_free", "released")
THEMES = (*LEVELS, "equal", "paired")


def strength(part, tag):
    if tag in ("graph", "local", "direct"):
        return estimates(part, tag)
    with np.load(HOME / "first" / f"view-{tag}-{part}.npz") as r:
        ptr = r["ptr"]
        z = r["pred"]
    return [z[a:b] for a, b in zip(ptr[:-1], ptr[1:], strict=True)]


@dataclass
class Source:
    words: list
    targets: tuple
    rule: Scope
    token: list

    def text(self, ids):
        a = np.asarray(ids, dtype=int)
        if a.ndim != 1 or (
            len(a) and (a[0] < 0 or a[-1] >= len(self.words) or (np.diff(a) <= 0).any())
        ):
            raise ValueError("Invalid excerpt order")
        return " ".join(self.words[i] for i in a)

    def evaluate(self, ids, j):
        if not self.targets[j]:
            return 0.0
        raw = tuple(y for i in ids for y in self.token[i])
        return rouge(raw, self.targets[j])


def panel(part):
    data = books(part)
    truth = refs(part)
    out = []
    for d, ref in zip(data, truth, strict=True):
        text = d.body.split()
        out.append(
            Source(
                text,
                tuple(normalize(s) for s in ref),
                Scope.from_cues(cues(text), d.words),
                [normalize(s) for s in text],
            )
        )
    return out


def weights(part, tag="graph"):
    make = aims(settings("graph"), "2")
    out = []
    for z in strength(part, tag):
        out.append(tuple(a.scores(z[:, j]) for j, a in enumerate(make)))
    return out


def build(part, tag="graph"):
    cfg = Plan(**json.loads(CHOICE.read_text()))
    sources = panel(part)
    objects = weights(part, tag)
    return [(s, cfg.build(s.rule, *r)[0]) for s, r in zip(sources, objects, strict=True)]


def references(part):
    grouped = json.loads((HOME / f"scope-{part}.json").read_bytes())
    short = drafts(part, "short", additional=True)
    tiny = drafts(part, "tiny", additional=True)
    listing = {}
    for i, rec in enumerate(grouped):
        listing[i] = {nm: [np.asarray(x, int) for x in rec[nm]] for nm in REFERENCE[:-1]}
        if i in short:
            listing[i]["released"] = [
                clip(m[i]["text"], c) for m, c in zip((tiny, short), CAPS, strict=True)
            ]
    return listing


def scores(active, z, d):
    """Report unmasked overlap on the requested population at each level, then both estimands."""
    a, b = active[:, 0], active[:, 1]
    short = z[b, :, 1].mean(0)
    tiny = z[a, :, 0].mean(0)
    return dict(tiny=tiny, short=short, equal=0.5 * (short + tiny), paired=z[a & b].mean((0, 2)))[d]


def summarize(name, part, panels, plans, key, comparators=None, store=None):
    if not len(plans) == len(panels):
        raise ValueError("One record per source")
    ids = [i for i, d in enumerate(panels) if d.targets[1]]
    assert all(not d.targets[0] or d.targets[1] for d in panels)
    names = list(plans[ids[0]])
    col = {k: i for i, k in enumerate(names)}
    ok = np.array([[bool(t) for t in panels[i].targets] for i in ids], bool)
    z = np.zeros((len(ids), len(names), 2))
    n = np.zeros_like(z)
    runs_used = np.full_like(z, np.nan)
    misses = np.full_like(z, np.nan)
    lost = np.full_like(z[:, :, 0], np.nan)
    mixture = np.zeros_like(lost)
    for r, i in enumerate(ids):
        row = panels[i]
        for j, k in enumerate(names):
            views = plans[i][k]
            assert len(views) == 2
            literal = []
            for l0, v in enumerate(views):
                if isinstance(v, str):
                    z[r, j, l0] = rouge(normalize(v), row.targets[l0])
                    n[r, j, l0] = len(v.split())
                    literal.append(None)
                else:
                    text = row.text(v)
                    n[r, j, l0] = len(v)
                    assert len(v) == len(text.split())
                    z[r, j, l0] = row.evaluate(v, l0)
                    runs_used[r, j, l0] = runs(v)
                    misses[r, j, l0] = float(bool(row.rule.omitted(v)))
                    literal.append(v)
            if all(x is not None for x in literal):
                lost[r, j] = len(np.setdiff1d(literal[0], literal[1], assume_unique=True))
            mixture[r, j] = int(literal[1] is None)
    if store:
        include = [k for k in store if k in col]
        out = dict(
            arms=include,
            target=[refs(part)[i] for i in ids],
            output=[
                [
                    [v if isinstance(v, str) else panels[i].text(v) for v in plans[i][k]]
                    for k in include
                ]
                for i in ids
            ],
        )
        (HOME / f"{name}_texts.json").write_text(json.dumps(out))
    np.savez_compressed(
        RESULTS / (name + ".npz"),
        scores=z.astype("f"),
        active=ok,
        methods=names,
        index=ids,
        lengths=n.astype("i"),
        excluded=lost.astype("f"),
    )
    rng = np.random.default_rng(9071)
    w = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=5000).astype("d")
    values = {}
    totals = []
    contrasts = []
    for j, k in enumerate(names):

        def avg(x):
            return float(np.nanmean(x)) if np.isfinite(x).any() else np.nan

        totals.append(
            dict(
                method=k,
                n=len(ids),
                lost=avg(lost[:, j]),
                lost_case=avg(np.where(np.isnan(lost[:, j]), np.nan, lost[:, j] > 0)),
                generated_long=mixture[:, j].mean(),
                **{
                    key1 + suffix: fn(data[ok[:, a], j, a])
                    for a, key1 in enumerate(LEVELS)
                    for suffix, fn, data in [
                        ("_runs", avg, runs_used),
                        ("_cue", avg, misses),
                        ("_blank", lambda x: avg(x == 0), n),
                        ("_over", lambda x, limit=CAPS[a]: avg(x > limit), n),
                    ]
                },
            )
        )
    for theme in THEMES:
        point = scores(ok, z, theme)
        length = scores(ok, n, theme)
        if theme == "equal":
            values[theme] = (values["tiny"] + values["short"]) * 0.5
            size = len(ids)
        else:
            if theme == "paired":
                mask = ok.all(1)
                y = z.mean(2)
            else:
                j = LEVELS.index(theme)
                mask = ok[:, j]
                y = z[:, :, j]
            u = w[:, mask]
            values[theme] = (u @ y[mask]) / u.sum(1, keepdims=True)
            size = int(mask.sum())
        for j, k in enumerate(names):
            totals[j].update({theme: point[j], theme + "_words": length[j], theme + "_n": size})
            for base in comparators or [key]:
                if base == k:
                    continue
                m = col[base]
                low, high = np.quantile(values[theme][:, j] - values[theme][:, m], [0.025, 0.975])
                contrasts.append(
                    dict(
                        method=k,
                        base=base,
                        level=theme,
                        n=size,
                        change=point[j] - point[m],
                        low=low,
                        high=high,
                    )
                )
    write(name, totals)
    write(name + "_diff", contrasts)
    for row in totals:
        if row["method"] in (*REFERENCE, key):
            print(row["method"], *[round(row[t], 5) for t in THEMES], flush=True)
    return totals
