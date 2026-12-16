"""Causality at the actual retained memory length, independently of rotary position."""

import mlx.core as mx


def causal(prior, active):
    """Use a shared, explicit triangular mask for cached multi-position requests.

    Some GPU shapes in the pinned runner give a different result with the
    implicit causal shortcut. No past requests, prompts or tokens are cached.
    """
    if prior < 0 or active < 1:
        raise ValueError("Check prior and active lengths")
    if active == 1:
        return None
    if not prior:
        return "causal"
    return mx.arange(prior + active)[None, :] <= prior + mx.arange(active)[:, None]
