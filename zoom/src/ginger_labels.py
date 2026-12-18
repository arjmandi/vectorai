"""Reference-only English scoring. Keep human alternatives at their original UTF-8 bytes."""

from dataclasses import dataclass

import numpy as np

from . import anise, fennel
from .caraway import read
from .caraway_scope import Scope
from .chervil_field import NO, NULL, YES
from .fennel_labels import coverage, screen
from .ginger import GOLD, HOME, N, inventory, load_np, public
from .ginger_choose import ANSWER, INDEX, NESTED, frozen, merge, requests
from .ginger_read import MODES
from .guten import check
from .velocity_store import check_seals

TASKS = ("passage", "words", "trim")
COUNTS = (
    "n",
    "eligible",
    "issued",
    "good",
    "false",
    "partial",
    "literal",
    "exact",
    "verdict",
    "right",
)
VOTES = {"none": None, "yes": YES, "no": NO}


@dataclass
class Gold:
    responses: tuple
    parent: frozenset
    answer: frozenset
    book: tuple
    pairs: frozenset

    @classmethod
    def make(cls, src, g):
        check(src.ids["id"] == g["id"])
        row = g["annotations"]
        marks = []
        for j, a, b, verdict in zip(
            row["passage_answer_candidate_index"],
            row["minimal_answers_start_byte"],
            row["minimal_answers_end_byte"],
            row["yes_no_answer"],
            strict=True,
        ):
            v = VOTES[verdict.lower()]
            check(-1 <= j < len(src.passages))
            if a >= 0:
                check(a < b <= len(src.raw) and v is None)
                src.raw[a:b].decode()
                v = a, b
            else:
                check(a == b == -1)
            marks.append((j if j >= 0 else None, v))
        check(len(marks) > 0)
        long = [p for p, t in marks if p is not None]
        short = [t for p, t in marks if t is not None]
        parent = frozenset(long if len(long) >= 2 else [])
        answer = frozenset(short if len(short) >= 2 else [])
        text = {}
        for u in answer:
            if isinstance(u, tuple):
                unit = src.visible(*u)
                if unit is not None:
                    text[u] = (unit,)
        spans = {j: (tuple(int(i) for i in src.passages[j, :2]),) for j in parent}
        pairs = frozenset((p, s) for p, s in marks if p in parent and s in answer)
        both = [(text[s], spans[p]) for p, s in pairs if s in text]
        return cls(tuple(marks), parent, answer, (text, spans, both), pairs)


def overlap(t, answers):
    if t is None:
        return 0.0
    if t in answers:
        return 1.0
    if isinstance(t, tuple):
        a, b = t
        return max(
            (
                2 * max(0, min(b, y) - max(a, x)) / (b - a + y - x)
                for x, y in (q for q in answers if isinstance(q, tuple))
            ),
            default=0.0,
        )
    return 0.0


def choices(e, src, issued):
    parent, words, trim, long, hull = [], [], [], [], []
    for i, j in issued:
        p = int(e.src[i, 0]) if i >= 0 else None
        parent.append(p)
        unit = (tuple(int(k) for k in src.passages[p, :2]),) if p is not None else ()
        long.append(unit)
        if j >= 0:
            u = e.unit[j]
            a, b = u[0][0], u[-1][1]
            hull.append(((a, b),))
            words.append(src.bytes(a, b))
            trim.append(src.bytes(a, b, True))
        else:
            check(j in (NULL, YES, NO))
            v = int(j) if j != NULL else None
            hull.append(unit if v is not None else ())
            words.append(v)
            trim.append(v)
    return (parent, words, trim), long, hull


def evaluate(actions, gold):
    parts = []
    for k, pred in enumerate(actions):
        target = gold.answer if k else gold.parent
        rows = []
        for t in pred:
            called = t is not None
            positive = t in target
            literal = k != 0 and isinstance(t, tuple)
            verdict = k != 0 and called and not literal
            rows.append(
                [
                    1,
                    bool(target),
                    called,
                    positive,
                    called and not target,
                    overlap(t, target),
                    literal,
                    literal and positive,
                    verdict,
                    verdict and positive,
                ]
            )
        parts.append(rows)
    return np.stack(parts, axis=1).astype("d")


def retained(z, units, index):
    buf = np.zeros(z.shape[:2], bool)
    byunit = {}
    for j, k in enumerate(index):
        if units[k]:
            byunit.setdefault(units[k], []).append(j)
    for u, ids in byunit.items():
        buf[ids] = coverage(z[ids], u)
    return buf


def shown(z, gold, predictions, long, hull, qa, index):
    passage, words, trim = predictions
    support = retained(z, long, index)
    visible = retained(z, hull, index)
    pointer = qa[index, 1]
    result = dict(
        offered=support,
        located=support * qa[index, 0, 3, None],
        given=visible,
        hidden=(pointer[:, 2, None] > 0) & ~visible,
        alarm=visible * pointer[:, 4, None],
        literal=visible * pointer[:, 6, None],
        exact=visible * pointer[:, 7, None],
        verdict=visible * pointer[:, 8, None],
        right=visible * pointer[:, 9, None],
    )
    for j, name, t in ((1, "", words), (2, "trim_", trim)):
        joint = np.array([(p, s) in gold.pairs for p, s in zip(passage, t, strict=True)])
        result[name + "correct"] = visible * qa[index, j, 3, None]
        result[name + "overlap"] = visible * qa[index, j, 5, None]
        result[name + "aligned"] = support & visible & joint[index, None]
    return result


def opportunity(e, src, gold):
    text = gold.book[0]
    own = set(map(int, e.src[:, 0]))
    long = e.src[:, 1:3]
    short = e.src[:, 3:5]

    def contains(box):
        return any(np.any((box[:, 0] <= a) & (b <= box[:, 1])) for ((a, b),) in text.values())

    spans = {(u[0][0], u[-1][1]) for u in e.unit}
    a = {src.bytes(*r) for r in spans}
    b = {src.bytes(*r, True) for r in spans}
    word = set()
    trim = set()
    for (interval,) in text.values():
        word.add(src.bytes(*interval))
        trim.add(src.bytes(*interval, True))
    return dict(
        n=1,
        long_gold=bool(gold.parent),
        short_gold=bool(gold.answer),
        literal_gold=any(isinstance(t, tuple) for t in gold.answer),
        verdict_gold=any(isinstance(t, int) for t in gold.answer),
        multiple=len(gold.answer) > 1,
        valid_words=bool(text),
        candidate=bool(gold.parent & own),
        parent=contains(long),
        crop=contains(short),
        word=bool(word & gold.answer),
        trim=bool(trim & gold.answer),
        word_proposed=bool(a & gold.answer),
        trim_proposed=bool(b & gold.answer),
        marked=len(gold.responses),
        aligned=bool(gold.pairs),
    )


def grade(e, src, gold, t):
    j = e.j
    first, extra = t["first"][j], t["extra"][j]
    wide, cue = Scope.make(e.bits, "wide"), Scope.make(e.bits, "cue")
    used, runs, kept, broken = fennel.audit(first, e.ids, wide, cue)
    other = anise.properties(extra, wide, cue, e.ids)
    z = merge(first, extra)
    a, b = z[..., 0], z[..., 1]
    metric = dict(
        words=np.vstack([used, other["words"]]),
        runs=np.vstack([runs, other["runs"]]),
        small=((a >= 0) & (b - a <= 4)).sum(-1),
        loss=np.vstack([np.column_stack([np.zeros(len(used)), ~kept]), other["loss"]]),
        wide_break=np.vstack([broken, other["wide_break"]]),
    )
    metric.update(screen(z, gold.book))
    predictions, long, hull = choices(e, src, t["issued"][j])
    qa = evaluate(predictions, gold)
    metric.update(shown(z, gold, predictions, long, hull, qa, INDEX))
    extra = shown(z, gold, predictions, long, hull, qa, np.full_like(INDEX, ANSWER))
    metric.update({"field_" + k: v for k, v in extra.items()})
    for key in ("text", "both", "long", "given", "correct", "field_given", "field_correct"):
        check((np.diff(metric[key][NESTED].astype("f"), axis=1) >= 0).all())
    return qa, metric, opportunity(e, src, gold)


def paired():
    check_seals("GINGER-EVAL-PREDICTIONS", "GINGER-LOCK-PLAN")
    flags = load_np(HOME / "overlap.npz", public("overlap")[0]["sha"])["flags"]
    states = [frozen(mode) for mode in MODES]
    stream = [requests(mode) for mode in MODES]
    labels = read(GOLD, inventory()["labels"])
    for j, (r1, r2, label, flag) in enumerate(zip(*stream, labels, flags, strict=True)):
        s, u = r1
        other, v = r2
        check(j == u.j == v.j and s.ids == other.ids and np.array_equal(u.src, v.src))
        g = Gold.make(s, label)
        yield (
            s.title,
            not flag.any(),
            [grade(e, s, g, t) for e, t in zip((u, v), states, strict=True)],
        )
    check(j + 1 == N)
