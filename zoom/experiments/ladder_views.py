"""Read the precomputed word proposals without importing any transformer runtime."""

from dataclasses import dataclass

import numpy as np
from rapidfuzz.distance import LCSseq

from src.ladder import Aim, Lens, Proposal, evaluate, ladder, plan
from src.overview import BUDGETS, overlap, tokens
from src.scope import cues

from .ladder_data import ROOT, VALID
from .scidata import load

LEVELS = ("short", "medium", "long")


@dataclass
class Sheet:
    part: str
    i: int
    identifier: str
    choice: np.ndarray
    group: Proposal
    sentences: list[str]
    offsets: np.ndarray
    words: list[list[str]]
    terms: list[tuple]
    z: np.ndarray
    target: list | None
    source: str | None

    def text(self, view):
        return " ".join(
            " ".join(self.words[q.sentence][q.start : q.stop]) for q in self.group.quote(view)
        )

    def quotes(self, view):
        result = []
        for q in self.group.quote(view):
            j = q.sentence
            take = self.words[j]
            i = int(self.choice[j])
            start = int(self.offsets[j]) + sum(len(w) + 1 for w in take[: q.start])
            seq = " ".join(take[q.start : q.stop])
            end = start + len(seq)
            loc = int(self.offsets[j])
            if self.sentences[j][start - loc : end - loc] != seq:
                raise ArithmeticError("Broken address")
            result.append((i, start, end, seq))
        if any(a[2] > b[1] for a, b in zip(result, result[1:], strict=False)):
            raise ArithmeticError("Overlapping citations")
        return result

    def ids(self, view):
        return [w for k in view for w in self.terms[k]]

    def quick(self, j, view):
        x = self.ids(view)
        y = self.target[j]
        return 2 * LCSseq.similarity(x, y) / max(1, len(x) + len(y))

    def metrics(self, path, body=None):
        levels = []
        missed = extra = kept = half = stops = 0
        changes = 0
        fragments = []
        seen = set()
        sizes = []
        for j, view in enumerate(path):
            q = self.quotes(view)
            fragments.append(len(q))
            sizes.append(len(view))
            if len(view) > BUDGETS[j] or sum(len(a[3].split()) for a in q) != len(view):
                raise ArithmeticError("Invalid visible count")
            if body is not None and not all(body[a:b] == text for _, a, b, text in q):
                raise ArithmeticError("Untraceable quote")
            if j:
                delta = set(path[j - 1]) - set(view)
                changes += int(len(delta) > 0)
                missed += len(delta)
            seen.update(view)
            visible = self.ids(view)
            if tokens(" ".join(a[-1] for a in q)) != visible:
                raise ArithmeticError("Display and scoring disagree")
            levels.append(overlap(visible, self.target[j]))
            if self.group.scope.omitted(view):
                raise ArithmeticError("Lost a caution marker")
            take = np.zeros(len(self.terms), bool)
            take[list(view)] = True
            for interval in self.group.quote(view):
                a, b = interval.start, interval.stop
                words = self.words[interval.sentence]
                if a > 0 or b < len(words):
                    half += 1
                flags = cues(words, True)
                extra += int(np.sum(flags) - np.sum(flags[a:b]))
                kept += int(np.sum(flags[a:b]))
                stops += int(words[b - 1].endswith((".", "!", "?")))
        scores = np.asarray(levels)
        return dict(
            macro=scores[:, 2].mean(),
            short=scores[0, 2],
            medium=scores[1, 2],
            long=scores[2, 2],
            r1=scores[:, 0].mean(),
            r2=scores[:, 1].mean(),
            unique=len(seen),
            lost_words=missed,
            transitions=changes,
            words_0=sizes[0],
            words_1=sizes[1],
            words_2=sizes[2],
            empty=sum(not s for s in sizes),
            runs_0=fragments[0],
            runs_1=fragments[1],
            runs_2=fragments[2],
            runs=sum(fragments),
            partial=half,
            punct=stops,
            extended_outside_fragment=extra,
            extended_in_fragment=kept,
        )


def sheets(part):
    records = load(part)
    for begin in range(0, len(records), 12):
        with np.load(ROOT / f"source-{part}-{begin}.npz") as r:
            ids, choice, ptr, sent, length, flags = (
                r[k] for k in ("ids", "choice", "ptr", "sent", "length", "caution")
            )
        for k, ident in enumerate(ids):
            i = begin + k
            row = records[i]
            assert row["id"] == ident
            this = slice(sent[k], sent[k + 1])
            selected = choice[this]
            group = Proposal.build(length[this], flags[ptr[k] : ptr[k + 1]])
            seq = [row["sentences"][j] for j in selected]
            words = [s.split() for s in seq]
            assert all(" ".join(w) == s for s, w in zip(seq, words, strict=True))
            assert np.array_equal(group.length, list(map(len, words)))
            terms = [()] * len(group.valid)
            flat = [t for v in words for t in v]
            assert np.array_equal(cues(flat), flags[ptr[k] : ptr[k + 1]])
            for h, w in zip(group.positions, flat, strict=True):
                terms[h] = tuple(tokens(w))
            references = [tokens(s) for s in row["targets"]] if part in VALID else None
            if part not in VALID and "targets" in row:
                raise ValueError("Unexpected target")
            yield Sheet(
                part,
                i,
                str(ident),
                selected,
                group,
                seq,
                np.array(row["offsets"])[selected],
                words,
                terms,
                np.fromiter((len(t) for t in terms), int),
                references,
                row.get("source"),
            )


def forecasts(part, arm):
    with np.load(ROOT / f"pred-{arm}-{part}.npz") as f:
        ptr = f["ptr"]
        v = f["pred"]
    if tuple(v.shape) != (ptr[-1], 3, 4) or np.any(v < 0) or not np.isfinite(v).all():
        raise ValueError("Invalid scores")
    return [v[i:j] for i, j in zip(ptr[:-1], ptr[1:], strict=True)]


def collect(parts, arm):
    return [a for p in parts for a in forecasts(p, arm)]


def setup(
    runs=(2, 6, 10),
    least=5,
    offset=(20, 112, 185),
    fee=0.05,
    mention=0.03,
    pair=0.25,
    focus=0.5,
    future=0.0,
):
    return Lens(
        tuple(
            Aim(h, least, d, fee, mention, pair, focus) for h, d in zip(runs, offset, strict=True)
        ),
        future,
    )


def readout(sheet, x, lens, mode="ascend", iterations=1, weights=(1.0, 1.0, 1.0)):
    goals = lens.goals(sheet.group, x)
    if mode == "plan":
        return plan(goals, iterations, weights)[0]
    return ladder(goals, mode)


def assess(sources, predictions, lens, mode="ascend", iterations=1, weights=(1.0, 1.0, 1.0)):
    y = []
    lengths = []
    choices = []
    vals = []
    for sheet, pred in zip(sources, predictions, strict=True):
        goals = lens.goals(sheet.group, pred)
        if mode == "plan":
            path, _ = plan(goals, iterations, weights)
        else:
            path = ladder(goals, mode)
        vals.append(evaluate(goals, path))
        lengths.append(list(map(len, path)))
        y.append([sheet.quick(j, v) for j, v in enumerate(path)])
        choices.append(path)
    return dict(
        macro=np.mean(y),
        **dict(zip(LEVELS, np.mean(y, axis=0), strict=True)),
        **{f"len{j}": v for j, v in enumerate(np.mean(lengths, axis=0))},
        **{f"obj{j}": v for j, v in enumerate(np.mean(vals, axis=0))},
    ), choices
