"""State and edit observations from source-only forecasts, before seeing references."""

from dataclasses import dataclass

import numpy as np

from .edit_graph import Comparison, choose_anchors

OBSERVED = ("soft", "hard", "near", "attention", "rich", "flow")
ANCHORS = 5


@dataclass
class Source:
    word: np.ndarray
    sentence: np.ndarray
    concept: np.ndarray
    predictions: dict

    def __post_init__(self):
        n = len(self.word)
        if (
            self.word.shape != (n, 68)
            or self.sentence.ndim != 2
            or self.sentence.shape[1] != 54
            or self.concept.shape != (n,)
            or set(self.predictions) != set(OBSERVED)
            or any(z.shape != (n, 3, 4) for z in self.predictions.values())
        ):
            raise ValueError("Check upstream feature arrays")

    def labels(self, group):
        if len(self.word) != len(group.positions) or len(self.sentence) != len(group.length):
            raise ValueError("Unmatched words and sentences")
        return np.repeat(np.arange(len(group.length)), group.length)


def intervals(group, vertices):
    result = []
    for p in vertices:
        q = group.quote(p)
        length = np.array([v.stop - v.start for v in q] or [0])
        full = sum(v.start == 0 and v.stop == group.length[v.sentence] for v in q)
        result.append(
            [
                len(q),
                full,
                length.mean(),
                length.max(),
                length.min(),
                length.std(),
                sum(v.start == 0 for v in q),
                sum(v.stop == group.length[v.sentence] for v in q),
                len({v.sentence for v in q}),
                np.square(length).sum(),
                len(p) / max(1, sum(group.length[x.sentence] for x in q)),
            ]
        )
    return np.asarray(result, dtype="f")


def predict_arrays(obs):
    return np.stack([obs.predictions[name] for name in OBSERVED], axis=1).astype("f")


def membership(mask, level, obs, groups, source, pred):
    n = len(mask)
    totals = mask.sum(1)
    count = np.maximum(1, totals)[:, None]
    length = totals.astype(float)
    expected = (20.0, 112.0, 185.0)[level]
    billing = length + expected
    norm = np.maximum(1.0, length)
    code = obs.word.astype("f")
    loc = obs.sentence.astype("f")
    pick = mask.astype("f")
    mass = pick @ code
    ntok = mass[:, 1]
    per = pick @ loc[source]
    focus = pred[:, :, level, :]
    estimates = (pick @ focus.reshape(len(source), -1)).reshape(n, len(OBSERVED), 4)
    other = pick @ pred.mean(axis=1).reshape(len(source), -1)
    # An adjacency reward is earned only when both words are shown, within
    # a single quotation. Count repeated concepts once for diversity features.
    edge = (mask[:, :-1] & mask[:, 1:] & (source[1:] == source[:-1])[None, :]).astype("f")
    pair = edge @ focus[:-1, :, 2]
    tied = np.zeros((n, len(source)), dtype="f")
    np.maximum.at(tied.T, obs.concept, pick.T)
    unique = tied.sum(1)
    repeated = length - unique
    first = mask.argmax(axis=1)
    last = len(source) - 1 - mask[:, ::-1].argmax(axis=1)
    a = first[:, None].ravel()
    b = last[:, None].ravel()
    lo = loc[source[a], 0]
    hi = loc[source[b], 0]
    labels = np.zeros((n, len(loc)), dtype="f")
    np.maximum.at(labels.T, source, pick.T)
    touched = labels.sum(1)
    capacity = labels @ np.asarray(groups.length, dtype="f")
    sit = loc[:, 7:10]
    maximum = np.where(labels[:, :, None] > 0, sit[None, :, :], -np.inf).max(1)
    maximum[touched == 0] = 0
    shape = intervals(groups, [tuple(groups.positions[v]) for v in mask])
    profile = np.column_stack(
        [
            length,
            ntok,
            np.abs(length - expected),
            lo,
            hi,
            hi - lo,
            unique,
            repeated,
            repeated / norm,
            touched,
            capacity,
            length / np.maximum(capacity, 1.0),
            shape,
            (labels @ sit) / np.maximum(1.0, touched[:, None]),
            maximum,
            per[:, 7:10] / count,
            (labels @ (sit**2)) / np.maximum(1.0, touched[:, None]),
        ]
    )
    # Target estimates correspond to the same frozen forecasts for each
    # control. Ratios, means and totals expose different length effects.
    gain = estimates[:, :, 0]
    point = estimates[:, :, 1]
    mention = estimates[:, :, 3]
    primary = (
        0.5 * (gain + point) + 0.25 * pair + 0.03 * mention - 0.05 * shape[:, 0:1]
    ) / billing[:, None]
    prior = np.column_stack(
        [
            primary,
            gain / (ntok + expected)[:, None],
            point / billing[:, None],
            mention / count,
            pair / count,
            gain,
            point,
            mention,
            pair,
        ]
    )
    compact = focus[:, :, 0].mean(1)
    peaks = np.where(mask, compact[None, :], 0.0).max(1)
    lows = np.where(mask, compact[None, :], np.inf).min(1)
    lows[totals == 0] = 0.0
    sd = np.sqrt(np.maximum(0, (pick @ (compact**2)) / norm - (pick @ compact / norm) ** 2))
    bounds = np.column_stack(
        [
            peaks,
            lows,
            sd,
            compact[a],
            compact[b],
            code[a, 4],
            code[b, 9],
            code[b, 10],
            code[a, -5],
            code[b, -4],
        ]
    )
    feature = np.column_stack([profile, prior, bounds, other / count, per / count, mass / count])
    feature[length == 0, 3:6] = 0
    # One row of descriptors for each changed word. The graph sees these on
    # the added, removed and unchanged portions separately.
    visible = np.column_stack(
        [
            np.ones(len(source)),
            code[:, [1, 2, 8, 9, 19, 20, 21, 24, 25, -1]],
            loc[source, 7:10],
            loc[source, 4],
            focus.mean(axis=1),
            focus[:, :, 0],
        ]
    ).astype("f")
    return feature.astype("f"), visible


def measure(alternatives, obs, level, anchors=ANCHORS):
    group = alternatives.guarded
    source = obs.labels(group)
    pred = predict_arrays(obs)
    mask = alternatives.masks[level][:, group.positions]
    score = alternatives.priority[level]
    selected = choose_anchors(mask, score, anchors)
    graph = Comparison.make(len(mask), selected)
    x, visible = membership(mask, level, obs, group, source, pred)
    keep = mask[graph.i] & mask[graph.j]
    portion = mask.astype("f") @ visible
    both = keep.astype("f") @ visible
    remove = portion[graph.i] - both
    insert = portion[graph.j] - both
    overlap = both[:, 0] / np.maximum(1.0, remove[:, 0] + insert[:, 0] + both[:, 0])
    x = np.column_stack([score, x]).astype("f")
    if not all(np.isfinite(y).all() for y in (x, both, remove, insert)):
        raise ValueError("Nonfinite descriptors")
    return Reading(selected, x, overlap, np.stack([remove, insert, both], axis=1))


@dataclass
class Reading:
    anchors: np.ndarray
    x: np.ndarray
    overlap: np.ndarray
    common: np.ndarray

    def graph(self, factor=0.0):
        return Comparison.make(len(self.x), self.anchors, 1.0 + factor * self.overlap)

    def inputs(self, flavor="change", reverse=False, select=None):
        g = self.graph()
        sel = slice(None) if select is None else select
        side = self.common[sel]
        a, b = (g.j, g.i) if reverse else (g.i, g.j)
        left, right = (side[:, 1], side[:, 0]) if reverse else (side[:, 0], side[:, 1])
        u = self.x[a[sel]].astype("f")
        v = self.x[b[sel]].astype("f")
        delta = v - u
        if flavor == "difference":
            return delta
        if flavor != "change":
            raise ValueError(flavor)
        parts = (left, right, side[:, 2])
        means = [p / np.maximum(p[:, 0:1], 1.0) for p in parts]
        return np.column_stack(
            [delta, u[:, :36], v[:, :36], *parts, *means, self.overlap[sel]]
        ).astype("f")
