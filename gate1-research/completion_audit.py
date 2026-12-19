"""Calibration of numerical tolerance and the contribution of the projected-out error."""

import numpy as np
from completion_code import TEMPS, Map, encode, solve
from factor_lab import ROOT, fc, heads, isolated, law
from style import PRIOR, read_prior

from common import save_json
from innovation_run import path
from machine import attributes, words


def probe(mapper, temp, mode):
    def field(u):
        return mapper.field(u, temp, project=(mode == "ode"))

    z = mapper.z
    rng = np.random.default_rng(12816)
    a = mapper.project(rng.normal(size=z.shape))
    a /= np.linalg.norm(a)

    def deriv(h):
        return (field(z + h * a) - field(z - h * a)) / (2 * h)

    v = deriv(0.0001)
    w = deriv(0.00005)
    orth = v - mapper.project(v)
    b = orth / np.linalg.norm(orth).clip(min=1e-12)
    reverse = (field(z + 0.0001 * b) - field(z - 0.0001 * b)) / 0.0002
    one = np.zeros_like(z)
    i = np.argmax(np.sum(v * v, axis=1))
    one[i] = b[i] / np.linalg.norm(b[i]).clip(min=1.0e-12)
    mixed = (field(z + 0.0001 * one) - field(z - 0.0001 * one)) / 0.0002
    mixed[i] = 0

    def raw(u):
        return mapper.field(u, temp, project=False)

    remote_mass = (raw(z + 0.0001 * one) - raw(z - 0.0001 * one)) / 0.0002
    remote_mass[i] = 0
    return dict(
        forward=float(np.sum(b * v)),
        reverse=float(np.sum(a * reverse)),
        step_error=float(np.linalg.norm(v - w)),
        remote=float(np.linalg.norm(mixed)),
        remote_mass=float(np.linalg.norm(remote_mass)),
    )


def run():
    prior = read_prior()
    head, word = heads()
    rows = []
    with isolated("completion_code", PRIOR) as c:
        for name in ("structured", "reordered"):
            key = "16-" + name + "-420"
            y = np.load(path(key))
            packet = (ROOT / "tmp" / "pilot" / (key + "-linear")).read_bytes()
            g, ids, coef, _ = fc.read(packet)
            z = law.A * g.expand(ids, coef)
            op = Map(g, ids, z, prior)
            for temp in TEMPS:
                for mode in ("ode", "relaxed"):
                    cross = probe(op, temp, mode)
                    wire = encode(packet, mode, temp, 2.0)
                    result = c.request(wire)
                    ref = solve(wire, prior, 32)
                    info = {}
                    fields = attributes.infer(ref, head)[0]
                    tokens = words.predict(ref, word)
                    for steps in (8, 16):
                        pred = result["z"] if steps == 16 else solve(wire, prior, steps)
                        info[steps] = dict(
                            rel=float(np.linalg.norm(ref - pred) / np.linalg.norm(ref)),
                            sse=float(np.sum((y - pred) ** 2)),
                            facts=int((fields != attributes.infer(pred, head)[0]).any(1).sum()),
                            clauses=int((tokens != words.predict(pred, word)).any(1).sum()),
                        )
                    row = dict(**cross, source=name, temp=temp, mode=mode, results=info)
                    rows.append(row)
                    save_json(ROOT / "completion-check.json", rows)
                    print(
                        name, temp, mode, round(cross["forward"], 5), info[8], info[16], flush=True
                    )


if __name__ == "__main__":
    run()
