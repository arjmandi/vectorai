"""Fit and choose a label-free book router on disjoint editions."""

import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from src.data import CACHE, OUT, key
from src.library_route import Gate, Titles, posterior, prefix_free, quantity

from .common import write
from .volume_data import full, gold, titles

HOME = CACHE / "library"
SAVE = OUT / "library"
GATE = SAVE / "gate.npz"


def material(part):
    ix = titles(part)
    source = [full(j) for j in ix]
    texts = [r["docs"] for r in source]
    qs = [s for r in source for s in r["questions"]]
    where = np.repeat(np.arange(len(ix)), [len(r["questions"]) for r in source])
    shuffle = np.argsort([key("library:q/" + s) for s in qs], kind="stable")
    return texts, [qs[i] for i in shuffle], where[shuffle], shuffle


def original(part, stress=False):
    docs, qs, _, index = material(part)
    if stress:
        qs = list(map(prefix_free, qs))
    return docs, qs, index


def fit(x, j, l2=1.0, levels=4):
    conditional = x.ndim == 3
    shape = (x.shape[-1],) if conditional else (x.shape[1], levels)

    def objective(c):
        scores = x @ c.reshape(shape)
        loss = logsumexp(scores, axis=1) - scores[np.arange(len(x)), j]
        err = posterior(scores)
        err[np.arange(len(x)), j] -= 1
        g = (x * err[:, :, None]).sum((0, 1)) if conditional else x.T @ err
        return float(loss.sum() + 0.5 * l2 * (c @ c)), g.flatten() + l2 * c

    model = minimize(
        objective,
        np.zeros(int(np.prod(shape))),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=1200, ftol=1.0e-12),
    )
    if not model.success:
        raise ArithmeticError(model.message)
    return model.x.reshape(shape), model.fun, model.nit, float(abs(model.jac).max())


def measures(p, y, meta):
    order = np.argsort(-p, axis=1, kind="stable")
    ranks = np.where(order == y[:, None])[1] + 1
    val = p[np.arange(len(p)), y]
    norm = np.sum(p**2, axis=1)
    return dict(
        **meta,
        n=len(p),
        acc=np.mean(ranks == 1),
        top2=np.mean(ranks <= 2),
        top4=np.mean(ranks <= 4),
        mrr=np.mean(1 / ranks),
        nll=-np.log(val.clip(min=1e-70)).mean(),
        brier=np.mean(1 + norm - 2 * val),
        zero=np.sum(val == 0),
        maximum=p.max(1).mean(),
    )


def choose():
    HOME.mkdir(exist_ok=True)
    SAVE.mkdir(exist_ok=True)
    rows = []
    fields = {}
    target = {}
    count = {}
    inputs = {}
    times = []
    for part in ("train", "val"):
        docs, qs, labels, shuffle = material(part)
        m = [len(t) - 1 for k in titles(part) for t in gold(k)["target"]]
        count[part] = np.array(m)[shuffle]
        target[part] = labels
        t0 = time.perf_counter()
        book = Titles.from_text(docs)
        t1 = time.perf_counter()
        path = HOME / f"{part}.npz"
        book.save(path)
        t2 = time.perf_counter()
        book = Titles.load(path)
        t3 = time.perf_counter()
        for stress in (False, True):
            q = qs if not stress else list(map(prefix_free, qs))
            fields[part, stress] = book.fields(q)
            inputs[part, stress] = quantity(q)
        t4 = time.perf_counter()
        times.append(
            dict(
                part=part,
                questions=len(qs),
                bytes=path.stat().st_size,
                build=t1 - t0,
                save=t2 - t1,
                load=t3 - t2,
                twice=t4 - t3,
            )
        )
    write("library_title_index", times)
    models, masked = [], []
    for augmented in (False, True):
        versions = [False, True] if augmented else [False]
        x = np.concatenate([fields["train", s] for s in versions])
        y = np.tile(target["train"], len(versions))
        a = np.concatenate([inputs["train", s] for s in versions])
        b = np.tile(count["train"], len(versions))
        offset = a.mean(0)
        offset[0] = 0
        scale = np.maximum(a.std(0), 0.3)
        scale[0] = 1
        for reg in (1.0, 10.0, 50.0):
            coef, *_ = fit(x, y, reg)
            shape, *_ = fit((a - offset) / scale, b, reg)
            net = Gate(coef, shape, offset, scale)
            val = []
            for stress in (False, True):
                xf = fields["val", stress]
                xt = (inputs["val", stress] - offset) / scale
                for rate in (0.5, 0.75, 1.0, 1.25, 1.5):
                    params = dict(augmented=augmented, reg=reg, stress=stress, rate=rate)
                    p = posterior((xf @ coef) * rate)
                    rating = measures(p, target["val"], dict(**params, model="title"))
                    val.append(rating)
                    rows.append(rating)
                shape_row = measures(
                    posterior(xt @ shape),
                    count["val"],
                    dict(**params, model="quantity") | dict(rate=1.0),
                )
                rows.append(shape_row)
                if not stress:
                    qloss = shape_row
            for row in val:
                (masked if row["stress"] else models).append(
                    (row["nll"], qloss["nll"], net, row, qloss)
                )
    a = min(models, key=lambda v: v[0])
    h = min(models, key=lambda v: v[1])
    m = min(masked, key=lambda v: v[0])
    print(a[3], h[4], m[3])
    for model, dst in [(a, GATE), (m, SAVE / "gate_stress.npz")]:
        final = Gate(model[2].coef, h[2].shape, h[2].offset, h[2].scale, model[3]["rate"])
        final.save(dst)
    write(
        "library_gate_choice",
        [
            dict(component="title", **a[3]),
            dict(component="quantity_coefficients", **h[4]),
            dict(component="stress_only", **m[3]),
        ],
    )
    write("library_gate_val", rows)


def evaluate(part):
    docs, qs, labels, shuffle = material(part)
    book = Titles.from_text(docs)
    net = Gate.load(GATE)
    output = []
    grids = []
    for stress in (False, True):
        q = qs if not stress else list(map(prefix_free, qs))
        x = book.fields(q)
        score = x @ net.coef * net.rate
        main, c = net.predict(book, q)
        controls = {"gate": main}
        if stress:
            controls["retuned"] = Gate.load(SAVE / "gate_stress.npz").predict(book, q)[0]
        for name, j in [
            ("presence", 1),
            ("share", 2),
            ("uncommon", 5),
            ("ratio", 7),
            ("seen", 10),
            ("capital", 14),
            ("unique", 16),
            ("smooth", 19),
            ("smooth50", 20),
        ]:
            controls[name] = posterior(x[:, :, j])
        counts = np.array([len(t) - 1 for k in titles(part) for t in gold(k)["target"]])[shuffle]
        for tag, p in controls.items():
            output.append(measures(p, labels, dict(model=tag, stress=stress)))
        output.append(measures(c, counts, dict(model="quantity", stress=stress)))
        for steps in (1, 2, 4, 8, 16, 32, 64, 256, 1024, 4096, 1048576, 0):
            p = posterior(score, steps)
            z = np.abs(p - main).sum(1) * 0.5
            grids.append(
                measures(
                    p,
                    labels,
                    dict(
                        resolution=steps,
                        stress=stress,
                        mean_tv=z.mean(),
                        max_tv=z.max(),
                        changed=np.sum(p.argmax(1) != main.argmax(1)),
                    ),
                )
            )
    write(f"library_gate_{part}_control", output)
    write(f"library_gate_{part}_grid", grids)
    print(output[0], output[len(output) // 2])


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "choose":
            choose()
        else:
            evaluate(job)
