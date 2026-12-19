"""Independent finite-distribution calculations, followed by checks of the physical encoder."""

import argparse

import numpy as np

from src.pupil_law import MODES, Law, components
from src.vertex_study import verify

from .common import write
from .tally_audit import expected, features, law

LIMITS = dict(
    partition=1e-8,
    prob=1e-8,
    moment=1e-8,
    kl=1e-8,
    loss=0.002,
    terms=0.002,
    grad=0.002,
    head=0.002,
    padding=1e-12,
)


def direct(x, h, t, y, k, kind):
    """No scan. Enumerate distributions over the actual legal sets."""
    labels, c = features(len(x))
    cls = np.minimum(3, c)
    n = min(len(x) + 1, 4)
    start, hard, base, dx, dh = expected(x, h, t)
    gteacher = Law.from_scores(y)
    gstudent = Law.from_scores(x)
    cost = np.sum(labels * x, axis=(1, 2))
    original = np.sum(labels * y, axis=(1, 2))
    z = np.zeros(n)
    mean = np.zeros((len(y), 4, 2))
    div = np.zeros(n)
    change = np.zeros((n, len(x), 2))
    for j in range(n):
        use = cls == j
        z[j], p = law(original[use])
        log_z, u = law(cost[use])
        mean[:, j] = np.einsum("s,sij->ij", p, labels[use])
        div[j] = p @ (original[use] - z[j] - cost[use] + log_z)
        change[j] = np.einsum("s,sij->ij", u - p, labels[use])
    b = z / 4 + k[:n] / 2
    b[0] += np.log(2)
    prior = law(b)[1]
    errors = dict(
        partition=max(abs(start[:n] - gstudent.z[:n]).max(), abs(z - gteacher.z[:n]).max()),
        prob=abs(prior - gteacher.prior(k)[:n]).max(),
        moment=abs(mean - gteacher.means).max(),
        kl=abs(div - gteacher.divergence(gstudent)[:n]).max(),
    )
    if kind == "hard":
        return errors, base, np.r_[hard, np.zeros(4)], dx, dh
    joint, r = law(cost)
    uncond = np.einsum("s,sij->ij", r, labels)
    target = np.einsum("j,ijk->ik", prior, mean[:, :n])
    hj, q = law(h[:n])
    full = joint - (target * x).sum()
    head = hj - prior @ h[:n]
    center = prior @ div
    worst = div.max()
    mix = prior.copy()
    if kind == "guard":
        mix /= 2
        mix[div.argmax()] += 0.5
    scale = 0.5 / np.sqrt(max(1, t[:, 0].sum()))
    soft = (full + mix @ div) * scale + head
    grad = (uncond - target + np.einsum("j,jik->ik", mix, change)) * scale
    hgrad = np.zeros_like(dh)
    hgrad[:n] = q - prior
    return (
        errors,
        0.5 * (base + soft),
        np.r_[hard, full, center, head, worst],
        0.5 * (dx + grad),
        0.5 * (dh + hgrad),
    )


def audit(seed, kind):
    import mlx.core as mx

    rng = np.random.default_rng(35872 + seed)
    n = 1 + seed % 8
    scale = (0.3, 1.0, 7.0, 20.0)[seed // 8 % 4]
    x = rng.normal(size=(n, 2)) * scale
    h = rng.normal(size=4) * scale
    a = features(n)[0]
    t = a[int(rng.integers(len(a)))]
    y = rng.normal(size=x.shape) * scale
    k = rng.normal(size=4) * scale
    if seed % 8 == 0 or seed >= 32:
        # Exact ties where all class divergences are zero.
        x.fill(0.0)
        y.fill(0.0)
        h.fill(0.0)
        k.fill(0.0)
    e, value, terms, dx, dh = direct(x, h, t, y, k, kind)
    g = Law.from_scores(y)
    m = n + seed % 5 + 1

    def pad(z, fill=0.0):
        return mx.array(
            np.pad(z, [(0, m - n)] + [(0, 0)] * (z.ndim - 1), constant_values=fill)[None].astype(
                "f"
            )
        )

    q = mx.array(g.prior(k)[None].astype("f"))
    ent = mx.array(g.entropy[None].astype("f"))
    teacher = None if kind == "hard" else (pad(g.means), q, ent)

    def f(u, v):
        z, s = components(
            u, v, mx.arange(m)[None, :] < n, pad(t), mx.array([int(t[:, 0].sum())]), teacher, kind
        )
        return z.sum(), s[0]

    (actual, parts), (gx, gh) = mx.value_and_grad(f, argnums=(0, 1))(
        pad(x, 30.0), mx.array(h[None].astype("f"))
    )
    e.update(
        loss=abs(float(actual) - value),
        terms=abs(np.asarray(parts) - terms).max(),
        grad=abs(np.asarray(gx)[0, :n] - dx).max(),
        head=abs(np.asarray(gh)[0] - dh).max(),
        padding=abs(np.asarray(gx)[0, n:]).max(),
    )
    return e


def run(device):
    import mlx.core as mx

    mx.set_default_device(mx.cpu if device == "cpu" else mx.gpu)
    rows = []
    for kind in MODES:
        worst = {name: 0.0 for name in LIMITS}
        for seed in range(40):
            e = audit(seed, kind)
            for k, limit in LIMITS.items():
                if not e[k] <= limit:
                    raise ArithmeticError((kind, seed, k, e))
                worst[k] = max(worst[k], e[k])
        rows.append(dict(device=device, kind=kind, cases=40, **worst))
        print(device, kind, worst, flush=True)
    write(f"pupil_{device}_audit", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    verify("PUPIL-PLAN.sha256")
    verify("PUPIL-LAW.sha256")
    run("cpu" if args.cpu else "gpu")
