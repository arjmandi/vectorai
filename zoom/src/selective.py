"""Question-conditioned retrieval, selective reading, and action costs. No labels here."""

import numpy as np

from .slim_span import CONF, GAP, NULL, PEAK, PEAKCONF


def take(x, id):
    return x[np.arange(len(id))[:, None], id]


def proposed(prior, head=None, gain=0.0):
    """Fixed order before the first small or large reader is called."""
    b = np.asarray(prior, float)
    if b.ndim != 2 or not b.shape[1] or not np.isfinite(b).all():
        raise ValueError("Invalid source prior")
    if gain:
        if head is None or head.shape[:2] != b.shape or not np.isfinite(head).all():
            raise ValueError("The token head must be evaluated first")
        b = b + gain * head[:, :, 2]
    ids = np.argsort(-b, axis=1, kind="stable")
    return ids, take(b, ids)


def statistic(z, kind):
    if kind == "evidence":
        return z[..., PEAK] - 0.5 * z[..., NULL]
    if kind == "margin":
        return z[..., PEAK] - z[..., NULL]
    if kind == "peak":
        return z[..., PEAK]
    if kind == "joint":
        return z[..., PEAKCONF]
    if kind == "log":
        return z[..., CONF]
    if kind == "gap":
        return np.minimum(z[..., GAP], 8.0)
    raise ValueError("Unknown verification signal")


def small_score(prior, z, kind="evidence", weight=1.5):
    if z.shape[:2] != prior.shape or z.ndim != 3 or z.shape[-1] != 10 or not np.isfinite(z).all():
        raise ValueError("Expected finite scores for the observed small-model prefix")
    return prior + weight * statistic(z, kind)


def best(prior, readout, kind="evidence", weight=1.5):
    k = readout.shape[1]
    if not 1 <= k <= prior.shape[1]:
        raise ValueError("Incorrect number of observations")
    a = small_score(prior[:, :k], readout, kind, weight)
    return a.argmax(1)


# 0 means return the preview. The other actions call the identical full reader.
ACTIONS = (
    "preview",
    "fixed1",
    "fixed2",
    "fixed4",
    "fixed8",
    "two-1.35",
    "two-1.5",
    "two-1.7",
    "dual-1.5",
    "dual-1.7",
)


def prepare(prior, head, cost, query, cfg, small_raw=None, order=None):
    """Build only observable features. The small reader supplies exactly k responses per query."""
    from scipy.special import logsumexp

    from .pointer import votes

    k = cfg["k"]
    p = np.asarray(prior, float)
    if p.ndim != 2 or p.shape[1] != 8 or cost.shape != p.shape or len(query) != len(p):
        raise ValueError("Expected eight proposals for each question")
    n = len(p)
    ii = np.arange(n)
    if order is None:
        idx, b = proposed(p, head, cfg["gain"])
    else:
        idx, b = order
    old = take(p, idx)
    lens = take(cost, idx)
    links = b - logsumexp(b, axis=1, keepdims=True)
    signals = [
        b[:, :4],
        old[:, :4],
        links[:, :4],
        b[:, 0, None] - b[:, 1:5],
        b.mean(1),
        b.std(1),
        lens[:, :4],
        query,
        np.exp(links).max(1),
        np.sum(np.exp(links) * links, axis=1),
    ]
    if cfg["gain"] or k == 0:
        q, conf = votes(p, head, weight=2.0, bonus=0.15)
        pr = take(head, idx)
        pos = np.argmax(idx == q[:, None], axis=1)
        signals.extend(
            [
                pr[:, :3].reshape(n, -1),
                pos,
                conf,
                pr[:, 0, 2] - pr[:, 1, 2],
                pr[:, 0, 1] - pr[:, 0, 0],
            ]
        )
    else:
        if head is not None:
            raise ValueError("Direct mode should not evaluate the optional head")
    if k == 0:
        if small_raw is not None:
            raise ValueError("Uncharged small-reader data")
        return idx, b, pos, conf[:, 0], np.ascontiguousarray(np.column_stack(signals), "f")
    if small_raw is None or small_raw.shape != (n, k, 10) or not np.isfinite(small_raw).all():
        raise ValueError("Expose only the planned calls")
    z = small_raw
    score = small_score(b[:, :k], z, cfg["kind"], cfg["weight"])
    loc = score.argmax(1)
    item = z[ii, loc]
    # The confidence includes competing source addresses that have not yet been read.
    base = links[ii, loc] + item[:, PEAKCONF]
    signals.extend(
        [z.reshape(n, -1), item, loc, item[:, 1] - item[:, 0], base, score, base - links[ii, loc]]
    )
    for method in ("evidence", "margin", "peak", "joint", "log", "gap"):
        v = statistic(z, method)
        signals.extend([v, v[ii, loc]])
        if k > 1:
            signals.append(v[:, 0] - v[:, 1])
    if cfg["gain"]:
        h = pr[ii, loc]
        overlap = np.maximum(0, np.minimum(item[:, 1], h[:, 1]) - np.maximum(item[:, 0], h[:, 0]))
        union = np.maximum(item[:, 1], h[:, 1]) - np.minimum(item[:, 0], h[:, 0])
        signals.extend(
            [
                overlap / np.maximum(union, 1),
                item[:, :2] == h[:, :2],
                np.abs(item[:, :2] - h[:, :2]),
                item[:, PEAKCONF] + h[:, 3],
                b[ii, loc] - b[:, 0],
                loc == pos,
            ]
        )
    return idx, b, loc, base, np.ascontiguousarray(np.column_stack(signals), "f")


def vectorized(b, large, settings):
    """Price all full-reader actions for training and counterfactual evaluation only."""
    from .flow import replay

    if (
        b.ndim != 2
        or b.shape[1] != 8
        or large.shape != (*b.shape, 2)
        or not np.isfinite(large).all()
    ):
        raise ValueError("Expected the two held-out full-reader scores per address")
    evidence, null = np.moveaxis(large.astype(float), 2, 0)
    margin = evidence - 0.5 * null
    location = np.zeros((len(b), len(ACTIONS)), int)
    used = location.copy()
    for a, key in enumerate(ACTIONS[1:], 1):
        if key.startswith("fixed"):
            n = int(key[-1])
            used[:, a] = n
            location[:, a] = (b[:, :n] + 1.5 * margin[:, :n]).argmax(1)
        else:
            c = settings[key]
            if c["kind"] == "two":
                z = (evidence - c["null"] * null - c["center"]) * c["scale"]
                penalty = np.maximum(-c["limit"], -np.logaddexp(0.0, -z))
                location[:, a], used[:, a] = replay(b, penalty)
            else:
                n = 1 + (np.maximum.accumulate(margin, 1)[:, :-1] < c["conf"]).sum(1)
                n = np.where(b[:, 0] - b[:, 1] >= c["gap"], 1, np.minimum(n, c["maxdepth"]))
                used[:, a] = n
                location[:, a] = np.where(
                    np.arange(8) < n[:, None], b + 1.5 * margin, -np.inf
                ).argmax(1)
    return location, used


def verify(b, action, settings, probe):
    """Run exactly the requested calls in a batch. No access to unrequested scores."""
    n = len(b)
    if (
        b.shape != (n, 8)
        or action.shape != (n,)
        or not np.isfinite(b).all()
        or not ((action >= 0) & (action < len(ACTIONS))).all()
        or not (np.diff(b, axis=1) <= 0.0).all()
    ):
        raise ValueError("Malformed policy")
    done = action == 0
    best = np.full(n, -np.inf)
    loc = np.zeros(n, int)
    used = np.zeros(n, int)
    for k in range(8):
        active = np.flatnonzero(~done)
        if not len(active):
            break
        score = np.asarray(probe(active, k), float)
        if score.shape != (len(active), 2) or not np.isfinite(score).all():
            raise ValueError("Invalid reader response")
        used[active] += 1
        for a in np.unique(action[active]):
            sub = action[active] == a
            row = active[sub]
            v, z = score[sub].T
            key = ACTIONS[a]
            margin = v - 0.5 * z
            if key.startswith("fixed"):
                result = b[row, k] + 1.5 * margin
                done[row] = k + 1 >= int(key[-1])
            else:
                cfg = settings[key]
                if cfg["kind"] == "two":
                    s = (v - cfg["null"] * z - cfg["center"]) * cfg["scale"]
                    result = b[row, k] + np.maximum(-cfg["limit"], -np.logaddexp(0.0, -s))
                    done[row] = True if k == 7 else np.maximum(best[row], result) >= b[row, k + 1]
                else:
                    result = b[row, k] + 1.5 * margin
                    done[row] = (
                        (k + 1 >= cfg["maxdepth"])
                        | (b[row, 0] - b[row, 1] >= cfg["gap"])
                        | (margin >= cfg["conf"])
                    )
            improve = result > best[row]
            loc[row[improve]] = k
            best[row[improve]] = result[improve]
    assert done.all()
    return loc, used


def spending(tokens, visits):
    return (np.asarray(tokens, float) + 20.0 * np.asarray(visits, float)) / 195.0


def targets(merit, cost, source=0.5):
    """Paired differences remove query difficulty shared by two actions."""
    if merit.ndim != 3 or merit.shape[1:] != (len(ACTIONS), 4) or cost.shape != merit.shape[:2]:
        raise ValueError("Expected one score vector per action")
    value = merit[:, :, 1] + source * merit[:, :, 2]
    return np.column_stack([value[:, 1:] - value[:, 0, None], cost[:, 1:] * 0.075])


def policy(estimate, token, price, allowed="adaptive"):
    """Price conditional utility improvements, with exact cost for fixed actions."""
    n = len(estimate)
    m = len(ACTIONS) - 1
    if (
        estimate.shape != (n, 2 * m)
        or token.shape != (n, 8)
        or not np.isfinite(estimate).all()
        or not np.isfinite(price)
        or price < 0
        or (token <= 0).any()
    ):
        raise ValueError("Check decision inputs")
    gains = estimate[:, :m]
    prefix = spending(token, 1).cumsum(1)
    cost = np.clip(estimate[:, m:] / 0.075, prefix[:, :1], prefix[:, -1:])
    for j, k in enumerate((1, 2, 4, 8)):
        cost[:, j] = prefix[:, k - 1]
    if allowed == "adaptive":
        keep = range(1, len(ACTIONS))
    elif allowed == "static":
        keep = (1, 2, 3, 4)
    elif allowed == "direct":
        keep = (1, 2, 3, 4, 8, 9)
    elif allowed == "certificate":
        keep = (5, 6, 7)
    elif allowed == "one":
        keep = (1,)
    elif allowed == "one_rule":
        keep = (7,)
    else:
        raise ValueError("Unknown allowed action set")
    values = np.full((n, len(ACTIONS)), -np.inf)
    values[:, 0] = 0.0
    keep = np.asarray(list(keep))
    values[:, keep] = gains[:, keep - 1] - price * cost[:, keep - 1]
    return values.argmax(1)
