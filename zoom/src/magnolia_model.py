"""Give every estimate the same pre-existing and direct question information."""

from dataclasses import replace

import numpy as np

from .azalea_model import regional, span_features
from .guten import check
from .magnolia_words import augment, proxy


def merge(old, extra, count):
    check(old.names == extra.names and old.x.shape == extra.x.shape and 0 < count < len(old.names))
    check(np.array_equal(old.x[..., :count], extra.x[..., :count]))
    names = old.names + tuple("mag_" + t for t in extra.names[count:])
    check(len(set(names)) == len(names))
    return replace(old, names=names, x=np.concatenate([old.x, extra.x[..., count:]], axis=-1))


def regional_input(z, d, v, slot, word, likelihood, method, prior):
    old = regional(z, d, v, slot, "direct", prior)
    new = regional(z, d, proxy(word, method), slot, "direct", prior)
    return augment(likelihood, slot, merge(old, new, len(prior.names)))


def interval_input(t, rows, cols, slot, z, v, word, method, standard):
    old = span_features(t, rows, cols, slot, z, v, "direct", standard)
    new = span_features(t, rows, cols, slot, z, proxy(word, method), "direct", standard)
    return merge(old, new, old.names.index("word_inside_inside"))
