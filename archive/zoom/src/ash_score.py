"""Evaluate the effect of restoring a location in the original passage coordinates."""

import numpy as np
from scipy.special import softmax

from .ash import Field
from .rowan import TEMP, check


def chance(x, live):
    return softmax(np.where(live[:, :, None], np.asarray(x, dtype=float) / TEMP, -np.inf), axis=1)


def distribution(p, q, mask):
    check(
        p.shape == q.shape == (*mask.shape, 2)
        and np.isclose(p.sum(1), 1.0).all()
        and np.isclose(q.sum(1), 1.0).all()
    )
    distance = np.abs(p - q)
    shift = np.sum((p - q) * mask[:, :, None], axis=1)
    return dict(
        tv=0.5 * distance.sum(1).mean(1),
        mass_error=np.abs(shift).mean(1),
        outside=0.5 * (distance * ~mask[:, :, None]).sum(1).mean(1),
    )


def observed(pack, mask, selected, mode, rank):
    check(mask.shape == pack.ids.shape and mask.dtype == bool and not (mask & ~pack.doc).any())
    z = pack.choose(selected, mask if mode == "paid" else None, rank)
    check((z[:, 1] < z[:, 2]).all() and (z[:, 2] - z[:, 1] <= 30).all())
    return z


def decode(pack, ix, work, offer, live, reply, methods):
    """The full answer never enters this interface for a shortened read."""
    mask = reply.active[ix, : live.shape[1]]
    cls, logit = reply.logits(ix, mask, live)
    check(np.array_equal(live.sum(1), pack.length) and np.array_equal(work.d[ix], pack.length))
    model = Field.make(offer[:, :, :2], logit, live, mask)
    available = np.zeros_like(pack.ids, bool)
    available[pack.doc] = mask[live]
    selected = np.zeros((*pack.ids.shape, 2), "f")
    selected[:, 0] = cls
    for method in methods:
        v = model.render(method)
        # Apply the mask in Input.choose, only after the finite-logit checks.
        selected[pack.doc] = model.raw[live] if method == "paid" else v[live]
        z = observed(pack, available, selected, method, work.rank[ix])
        if method == "paid":
            check(np.array_equal(z, reply.answer[ix]))
        touches = ~pack.surviving(available, z)
        yield method, z, chance(v, live), touches


def compare(pack, ix, work, offer, live, reply, baseline, methods):
    reference = baseline.answer[ix]
    _, complete = baseline.logits(ix, live, live)
    actual = chance(complete, live)
    mask = reply.active[ix, : live.shape[1]]
    available = np.zeros_like(pack.ids, bool)
    available[pack.doc] = mask[live]
    possible = pack.surviving(available, reference)
    prior = (reply.answer[ix, 1:3] == reference[:, 1:3]).all(1)
    check(not (prior & ~possible).any())
    for method, z, probability, touches in decode(pack, ix, work, offer, live, reply, methods):
        success = (z[:, 1:3] == reference[:, 1:3]).all(1)
        check(not ((~possible) & success & ~touches).any())
        metrics = distribution(actual, probability, mask)
        yield (
            method,
            z,
            dict(
                **metrics,
                possible=possible,
                earlier=prior,
                same=success,
                gained=success & ~prior,
                lost=~success & prior,
                restored=success & ~possible,
                extended=touches,
            ),
        )
