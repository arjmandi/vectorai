"""Calibrate relation scores using label-free inference inputs and a training prior."""

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .edge_data import Article, pairs
from .edge_law import DEGREE, reverse_order

FLOOR = -7.0
TYPES = ("LOC", "ORG", "PER", "TIME", "NUM", "MISC")
FAMILIES = ("local", "context", "typed")
LOW = -1000.0


def partition(title):
    return int.from_bytes(hashlib.sha256(title.encode()).digest(), "big") % 5


def stack(parts):
    if not parts:
        raise ValueError("No inputs")
    features = tuple(parts[0])
    if not all(tuple(group) == features for group in parts):
        raise ValueError("Feature mismatch")
    return features, np.vstack(
        [np.column_stack(list(group.values())).astype("f") for group in parts]
    )


@dataclass
class Batch:
    index: np.ndarray
    folds: np.ndarray
    names: tuple
    design: np.ndarray
    sizes: tuple

    def select(self, family):
        n = FAMILIES.index(family)
        stop = sum(name.split(".", 1)[0] in FAMILIES[: n + 1] for name in self.names)
        return self.names[:stop], np.ascontiguousarray(self.design[:, :stop])


def next_best(raw, h, t, i, j, k, relation):
    """For each triple, the strongest *other* tail and head, with this relation."""
    panel = np.full((max(h.max(), t.max()) + 1,) * 2 + (DEGREE,), LOW, "f")
    panel[h, t] = raw

    def rest(a, b, r, axis):
        top = np.partition(panel, -2, axis=axis)
        if axis == 1:
            w = top[a, -1, r]
            v = top[a, -2, r]
        else:
            w = top[-1, a, r]
            v = top[-2, a, r]
        return np.where(w == b, v, w)

    base = raw[k, relation]
    return rest(i, base, relation, 1), rest(j, base, relation, 0)


def positions(article, i, j):
    """Each position comes from the supplied intervals. No token identity or gold type."""
    groups = article.entities
    count = len(groups)
    n = len(article.lines)
    lengths = np.asarray(list(map(len, article.lines)))
    offsets = np.r_[0, np.cumsum(lengths)]
    sizes = np.asarray(list(map(len, groups)))
    if np.any(sizes < 1):
        raise ValueError("Require one position for each entity")
    maximum = max(sizes, default=0)
    sentinel = 100000000
    token = np.full((count, maximum), sentinel, int)
    sentence = np.full((count, maximum), sentinel, int)
    widths = np.zeros(count, int)
    collocation = np.zeros((count, n), int)
    for k, group in enumerate(groups):
        for v, m in enumerate(group):
            article.literal(m)
            token[k, v] = offsets[m.sentence] + m.start
            sentence[k, v] = m.sentence
            collocation[k, m.sentence] += 1
            widths[k] = max(widths[k], m.stop - m.start)

    fields = {}
    for key, arr in (("sub", i), ("obj", j)):
        fields[key + "_count"] = sizes[arr]
        fields[key + "_width"] = widths[arr]
        fields[key + "_lines"] = (collocation[arr] > 0).sum(1)
        fields[key + "_order"] = arr
    for name, a in (("sentence", sentence), ("token", token)):
        for key, arr in (("sub", i), ("obj", j)):
            fields[key + "_" + name + "_first"] = a[arr].min(1)
            fields[key + "_" + name + "_last"] = np.where(a[arr] == sentinel, -1, a[arr]).max(1)
        left = a[i, :, None]
        right = a[j, None, :]
        dist = right - left
        ok = (left < sentinel) & (right < sentinel)
        fields[name + "_closest"] = np.where(ok, np.abs(dist), sentinel).min((1, 2))
        fields[name + "_first_gap"] = a[j].min(1) - a[i].min(1)
        fields[name + "_follows"] = np.any(ok & (dist >= 0), (1, 2))
    jointly = collocation[i] * collocation[j]
    fields["joint_sentences"] = (jointly > 0).sum(1)
    fields["joint_mentions"] = jointly.sum(1)
    fields["doc_size"] = np.full(len(i), int(offsets[-1]))
    fields["doc_lines"] = np.full(len(i), n)
    fields["doc_entities"] = np.full(len(i), count)
    return fields


def context(raw, law, h, t, i, j, k, r, reverse, n):
    """Directed competitor, rule and two-hop features for each active triple."""
    d = DEGREE
    base = raw[k, r]
    fields = {}
    inv = raw[reverse[k]]
    fields["reverse"] = inv[np.arange(len(k)), r]
    fields["reverse_best"] = inv.max(1)
    fields["reverse_id"] = inv.argmax(1)
    fields["reverse_count"] = (inv > -0.5).sum(1)
    fields["alt_obj"], fields["alt_sub"] = next_best(raw, h, t, i, j, k, r)
    fields["gap_obj"] = base - fields["alt_obj"]
    fields["gap_sub"] = base - fields["alt_sub"]
    both = np.concatenate((raw[k], inv), axis=1)
    both[np.arange(len(k)), r] = LOW
    chance = expit(both)
    count = law.freq[r]
    freq = law.total[r].astype("f")[:, None].clip(min=1)
    consequent = count / freq
    precedent = count / np.tile(law.total, 2).clip(min=1)[None, :]
    fields["impl_in"] = np.where(law.links.T[r], both, LOW).max(1)
    fields["impl_out"] = np.where(consequent == 1, both, LOW).max(1)
    fields["impl_floor"] = np.where(consequent == 1, both, 1000).min(1)
    fields["reach_in"] = np.where(law.reach.T[r], both, LOW).max(1)
    for name, rel in (("cause", precedent), ("effect", consequent)):
        fields[name + "_max"] = rel.max(1)
        peak = rel.argmax(1)
        fields[name + "_confidence"] = np.where(rel.max(1) > 0, both[np.arange(len(k)), peak], LOW)
        fields[name + "_chance"] = (rel * chance).max(1)
        fields[name + "_missing"] = (rel * (1 - chance)).max(1)
        fields[name + "_above"] = np.where(rel > 0.1, both, LOW).max(1)
        fields[name + "_symmetric"] = np.where(rel[:, d:] > 0.25, inv, LOW).max(1)
        fields[name + "_support"] = (rel * chance).sum(1)
    fields["frequent_unrelated"] = np.where(count == 0, both, LOW).max(1)
    fields["in_agreement"] = ((both > -0.5) & (count > 0)).sum(1)
    fields["conflicts"] = ((both > -0.5) & (count == 0)).sum(1)
    fields["paired"] = (count > 0).sum(1)
    yes = raw > -0.5
    strength = expit(raw)
    aggregate = strength.sum(0)
    edges = np.zeros((n, n), dtype="f")
    edges[h, t] = strength.max(1)
    sym = np.maximum(edges, edges.T)
    for key, axis, arr in (("out", h, i), ("in", t, j)):
        incidence = np.zeros((n, len(h)), "f")
        incidence[axis, np.arange(len(h))] = 1
        counts = incidence @ yes.astype("f")
        confidence = incidence @ strength
        fields[key + "_rel"] = counts[arr, r]
        fields[key + "_total"] = counts.sum(1)[arr]
        fields[key + "_margin"] = confidence[arr, r]
        fields[key + "_sum"] = confidence.sum(1)[arr]
        fields[key + "_degree"] = (sym > 0.5).sum(1)[arr]
    fields["rel_repeated"] = yes.sum(0)[r]
    fields["rel_mass"] = aggregate[r]
    fields["doc_found"] = np.full(len(k), yes.sum())
    fields["doc_degree"] = np.full(len(k), yes.sum() / n)
    fields["doc_mass"] = np.full(len(k), aggregate.sum())
    fields["doc_span"] = np.full(len(k), (yes.sum(0) > 0).sum())
    fields["peer_product"] = (sym[i] * sym[j]).max(1)
    fields["two_step"] = (edges[i] * edges.T[j]).max(1)
    fields["shared"] = ((sym[i] > 0.5) & (sym[j] > 0.5)).sum(1)
    return fields


def featurize(article, raw, law, mask, reverse):
    if not isinstance(article, Article):
        raise TypeError("Only source articles accepted")
    n = len(article.entities)
    h, t = pairs(n)
    k, r = np.nonzero(mask)
    if raw.shape != (len(h), DEGREE) or not np.isfinite(raw).all():
        raise ValueError("Corrupt margins")
    i = h[k]
    j = t[k]
    base = raw[k, r]
    other = raw[k].copy()
    other[np.arange(len(k)), r] = LOW
    best = other.max(1)
    local = dict(
        margin=base,
        relation=r,
        total=law.total[r],
        alternative=best,
        gap=base - best,
        second=np.partition(other, -2, axis=1)[:, -2],
        argmax=other.argmax(1),
        rank=(other > base[:, None]).sum(1),
        active=(other > -0.5).sum(1),
        competitors=expit(other).sum(1),
        median=np.median(other, axis=1),
        maximum=raw[k].max(1),
    )
    local.update(positions(article, i, j))
    for ix in range(DEGREE):
        local[f"rel_{ix}"] = r == ix
    shared = context(raw, law, h, t, i, j, k, r, reverse, n)
    kind = {}
    for side, arr in (("sub", i), ("obj", j)):
        for tag in TYPES:
            present = np.asarray([any(m.kind == tag for m in g) for g in article.entities])
            kind[side + "_" + tag] = present[arr]
    features = {}
    for label, cols in zip(FAMILIES, (local, shared, kind), strict=True):
        features.update({label + "." + key: value for key, value in cols.items()})
    return features


def make(docs, ptr, scores, law):
    sizes = tuple(len(doc.entities) for doc in docs)
    if not np.array_equal(ptr, np.cumsum([0, *(n * (n - 1) for n in sizes)])):
        raise ValueError("Different entity clusters")
    if scores.shape != (ptr[-1], DEGREE) or not np.isfinite(scores).all():
        raise ValueError("Incorrect score count")
    ids = []
    folds = []
    features = []
    for doc, n, a, b in zip(docs, sizes, ptr[:-1], ptr[1:], strict=True):
        raw = scores[a:b]
        rev = reverse_order(n)
        mask = law.expanded(raw > FLOOR, rev)
        take = np.flatnonzero(mask)
        if len(take):
            ids.append(a * DEGREE + take)
            folds.append(np.full(len(take), partition(doc.title), "i"))
            features.append(featurize(doc, raw, law, mask, rev))
    names, data = stack(features)
    if not np.isfinite(data).all():
        raise ValueError("Feature overflow")
    return Batch(np.concatenate(ids), np.concatenate(folds), names, data, sizes)
