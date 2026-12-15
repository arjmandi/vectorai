"""Price a mix of intact paragraphs and cropped views with the same latent source law."""

import numpy as np

from .finish_attention import probs
from .finish_field import Field, coefficients


def exposures(page, views, kind, bonus):
    """Probability that each required paragraph exposes the particular detail needed."""
    if not views or not 0 <= bonus <= 1:
        raise ValueError("Check coverage bonus and presentations")
    t = np.empty((len(views), len(page.keys)), "d")
    for j, (v, s, lex, d) in enumerate(
        zip(page.docs, page.score, page.overlap, page.dense, strict=True)
    ):
        weights = probs(kind, v.words, s, lex, d)
        take = np.stack([r[j] for r in views])
        if take.dtype != bool or take.shape != (len(views), len(weights)):
            raise ValueError("Invalid excerpt bitmap")
        t[:, j] = np.where(take.all(1), 1.0, (1 - bonus) * (take @ weights))
    return np.clip(t, 0, 1)


def expected(distribution, row, active, exposure):
    """Unrooted probability of seeing all required details and expected share of them."""
    u = np.asarray(exposure, "d")
    field = Field.from_law(distribution, row, active, 1.0)
    if (
        u.ndim != 2
        or not u.size
        or u.shape[1] != len(active)
        or not np.isfinite(u).all()
        or u.min() < 0
        or u.max() > 1
    ):
        raise ValueError("Invalid exposures")
    share = u @ field.linear
    e = np.stack([coefficients(v * field.w) for v in u])
    all_details = e @ distribution.complete[row, 0]
    if np.any(all_details > share + 1e-8) or np.any(share > 1 + 1e-8):
        raise ArithmeticError("Incompatible event probabilities")
    return share, all_details


def offers(page, views, distribution, row, active, config):
    """A fixed menu can be priced exactly without another call to a generative model."""
    u = exposures(page, views, config["kind"], config["whole"])
    share, together = expected(distribution, row, active, u)
    f = Field.from_law(distribution, row, active, config["alpha"])
    rooted = np.array([f.value(x) for x in u])
    whole = np.array([[np.all(flags) for flags in v] for v in views], "d")
    intact = expected(distribution, row, active, whole)[1]
    return dict(
        joint=(together + share) * 0.5,
        fractional=share,
        together=together,
        rooted=rooted,
        intact=intact,
    )
