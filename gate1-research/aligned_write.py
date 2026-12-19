"""Writer-side discrete inverse fit. No text, question, target identity, or intervention mask."""

import json

import numpy as np
import torch
from aligned_fit import HEADFILE, TRACE, allocate_record, coords, feature, path
from context_code import predict
from factor_lab import CAP, clock
from natural_code import HEADER, METHODS, encode
from natural_fit import cost

from common import verify
from particles_data import compress


def load(m):
    info = json.loads(TRACE.read_text())
    source = verify(path(m), info["models"][m]["sha256"])
    with np.load(source) as model:
        return source, dict(model)


def axes():
    info = json.loads(TRACE.read_text())
    with np.load(verify(HEADFILE, info["public_writer"]["sha256"])) as q:
        return dict(q)


def full_law(z, p, method):
    # Differentiate the deployed RK4 map. Direct models have independent weights.
    if method == "identity":
        return z

    def f(u, i=0):
        a = f"{i}_"
        if method == "point":
            x = torch.cat((u, z), dim=-1)
        else:
            left = torch.cat((torch.zeros_like(u[:1]), u[:-1]))
            right = torch.cat((u[1:], torch.zeros_like(u[:1])))
            q, k = (u @ p[a + "att"]).chunk(2, dim=-1)
            context = q.softmax(-1) @ (k.softmax(0).T @ u)
            x = torch.cat((u, z, left, right, context), dim=-1)
        return torch.tanh(x @ p[a + "a"] + p[a + "b"]) @ p[a + "c"] + p[a + "d"] - 0.4 * (u - z)

    if method in ("one", "point"):
        return z + f(z)
    u = z
    if method in ("stack", "tied"):
        for i in range(4):
            u = u + 0.25 * f(u, i if method == "stack" else 0)
    elif method == "ode":
        for _ in range(4):
            a = f(u)
            b = f(u + 0.125 * a)
            c = f(u + 0.125 * b)
            d = f(u + 0.25 * c)
            u = u + (a + 2 * b + 2 * c + d) / 24
    else:
        raise ValueError(method)
    return u


def change(z, y, p, m, scale):
    z = torch.tensor(z, dtype=torch.float64, requires_grad=True)
    t = torch.tensor(y, dtype=torch.float64)
    weights = {k: torch.from_numpy(v).double() for k, v in p.items() if "_" in k}
    q = full_law(z, weights, m)
    value = scale**2 * ((q - t).square() - (z - t).square()).sum()
    (g,) = torch.autograd.grad(value, z)
    return q.detach().numpy(), g.numpy()


def update(z, y, model, m, scale, dist, init, cap):
    seq = np.arange(len(init))

    def merit(ids):
        x = z[ids]
        v = predict(x, model, m)
        return float(
            np.sum(dist[seq, ids], dtype=float)
            + scale**2 * (np.sum((v - y) ** 2) - np.sum((x - y) ** 2))
        )

    best = init
    score = merit(best)
    trace = [score]
    for step in (0.5, 1.0):
        pred, g = change(z[best], y, model, m, scale)
        np.testing.assert_allclose(pred, predict(z[best], model, m), atol=1e-10, rtol=1e-10)
        approx = dist + step * (g @ z.T).astype("f4")
        trial, _ = allocate_record(approx, model["frequency"], cap)
        value = merit(trial)
        trace.append(value)
        if value < score:
            best = trial
            score = value
    return best, dict(changes=int((init != best).sum()), improvement=trace[0] - score, trials=trace)


def propose(y, frm, axis, cap=CAP):
    _, p = load("identity")
    b = p["centers"].astype(float)
    start = clock()
    dist = cost(coords(y, feature(y, axis)), coords(b, feature(b, axis)))
    z = compress(b, frm)
    target = compress(y, frm)
    ids, _ = allocate_record(dist, p["frequency"], cap)
    init_s = clock() - start
    for m in METHODS:
        source, model = load(m)
        for k in ("centers", "frequency"):
            np.testing.assert_array_equal(p[k], model[k])
        for stage in ("base", "inverse"):
            if stage == "inverse" and m == "identity":
                continue
            t = clock()
            chosen, info = (
                (ids, {})
                if stage == "base"
                else update(z, target, model, m, float(frm["scale"]), dist, ids, cap)
            )
            wire = encode(chosen, p["frequency"], 2, m, cap)
            duration = init_s + clock() - t
            if stage == "base":
                if m == "identity":
                    body = wire[32:]
                else:
                    assert body == wire[32:]
            yield stage + "_" + m, wire, source, 32 + HEADER.unpack_from(wire)[7], duration, info


if __name__ == "__main__":
    from lexical_data import hidden
    from particles_data import frame

    torch.set_num_threads(1)
    for m, _wire, _p, used, t, info in propose(hidden("wild")[:6144], frame(), axes()):
        print(
            m,
            used,
            round(t, 3),
            info.get("changes", 0),
            round(info.get("improvement", 0), 2),
            flush=True,
        )
