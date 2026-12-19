"""One reconstructed document. Forward error and reciprocal directional derivatives."""

from time import perf_counter as clock

import numpy as np
import torch
from relation_law import Flow
from relation_probe import example
from surface_fit import ROOT

from common import save_json


def pair(net, site=66):
    valid = net.valid
    base = 0.98 * net.local + 0.02 * valid / valid.sum(1, keepdim=True)
    z = base.clone().requires_grad_()
    # Contrast two leading alternatives on the tangent space of this probability simplex.
    high = torch.argsort(z[site], descending=True, stable=True)[:2]
    u = torch.zeros_like(z)
    u[site, high] = torch.tensor([1.0, -1.0], dtype=z.dtype) / np.sqrt(2.0)
    a = net.drift(z)
    g = torch.autograd.grad((a * u).sum(), z)[0]
    g = (g - (g * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True)) * valid
    # Select a distinct region. Recurrence alone has no path between these sites.
    g[net.g == net.g[site]] = 0
    j = int(g.square().sum(1).argmax())
    v = torch.zeros_like(z)
    v[j] = g[j] / g[j].norm()
    assert j != site and net.g[j] != net.g[site]
    stats = []
    for step in (1.0e-5, 1.0e-6):

        def deriv(w, delta=step):
            assert (base[valid] > delta * w[valid].abs()).all()
            return (net.drift(base + delta * w) - net.drift(base - delta * w)) / (2 * delta)

        d = deriv(v)
        cross = float((d * u).sum())
        back = float((deriv(u) * v).sum())
        stripped = net.target(base + step * v, content=False) - net.target(
            base - step * v, content=False
        )
        stats.append(
            dict(
                epsilon=step,
                forward=cross,
                reverse=back,
                gap=abs(cross - back),
                without_attention=float((stripped * u).sum() / (2 * step)),
                other_rows=float(d[net.g != net.g[j]].norm()),
            )
        )
    return dict(
        first=site,
        second=j,
        group=[int(net.g[site]), int(net.g[j])],
        autodiff=float(g[j].norm()),
        measurements=stats,
    )


def assess(q, ref, truth):
    q = q.double()
    diff = q - ref
    mass = torch.sum(q * truth, 1)
    return dict(
        relative=float(diff.norm() / ref.norm()),
        maximum=float(diff.abs().max()),
        changed=int((q.argmax(1) != ref.argmax(1)).sum()),
        correct=int((truth.long().argmax(1) == q.argmax(1)).sum()),
        nll=float(-torch.log(mass.clamp_min(1.0e-30)).mean()),
        mass_error=float((q.sum(1) - 1.0).abs().max()),
        minimum=float(q.min()),
    )


def main():
    begin = clock()
    torch.set_num_threads(2)
    pkt, p, net, _, doc = example()
    full = Flow(pkt, p, net, dtype=torch.float64)
    small = Flow(pkt, p, net)
    truth = full.rows == torch.as_tensor(doc.ids.astype(int))[:, None]
    assert truth.any(1).all()
    coupling = pair(full)
    print("coupling", coupling, flush=True)
    out = []
    with torch.inference_mode():
        start = clock()
        ref = full.integrate(steps=64)
        print("reference", round(clock() - start, 2), flush=True)
        for k in (1, 2, 4, 8, 16, 32):
            for field in (small, full):
                if field is full and k != 32:
                    continue
                start = clock()
                q = field.integrate(steps=k)
                info = dict(
                    steps=k, dtype=str(q.dtype), seconds=clock() - start, **assess(q, ref, truth)
                )
                print(info, flush=True)
                out.append(info)
        first = small.solve("single")
        a = small.solve("frozen")
        analytic = small.local * np.exp(-3) + (1.0 - np.exp(-3)) * first
        assert torch.allclose(analytic, a, atol=2.0e-7)
        fixed = assess(a, ref, truth)
    save_json(
        ROOT / "relation-audit.json",
        dict(
            coupling=coupling,
            reference_steps=64,
            integration=out,
            frozen=fixed,
            elapsed_s=clock() - begin,
        ),
    )


if __name__ == "__main__":
    main()
