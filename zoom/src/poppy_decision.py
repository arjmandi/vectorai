"""Policy identification, selection and exact nested paths through the 220 earlier choices."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .guten import check
from .poppy_features import USE
from .poppy_learn import MODEL_SHAPE
from .poppy_value import DIRECT, ORDER, PROPOSED, ROUNDS

MIX = ("absolute", "centered", "average")
ALPHA = (0, 0.10, 0.35, 1, None)
AKEY = ("answer", "low", "medium", "joint", "evidence")
MODE = ("nested", "free")


@dataclass(frozen=True)
class Config:
    family: str
    name: str
    mode: str

    @property
    def tag(self):
        return self.name + "__" + self.mode


def book(old):
    rows = []
    for k, r, m, p in product(ORDER, ROUNDS, MIX, AKEY):
        rows.extend(Config(k, f"{k}_{r}_{m}_{p}", rule) for rule in MODE)
    for proposal in USE:
        rows.extend(Config("native", "consensus_" + proposal, rule) for rule in MODE)
    rows.extend(Config("old", k, "free" if k.endswith("__independent") else "nested") for k in old)
    check(len(set(x.tag for x in rows)) == len(rows) == 772)
    return rows


def labels(config):
    return [t.name if t.family == "old" else t.tag for t in config]


def designs(config):
    def group(part):
        return np.array([a.family in part for a in config])

    direct = group((*DIRECT, "native", "old"))
    field = group(PROPOSED)
    ordered = np.array([t.mode == "nested" for t in config])
    native = group(["native"])
    earlier = group(["old"])
    check(direct.sum() == 472 and field.sum() == 240 and ordered.shape == direct.shape)
    check((direct & field).sum() == 0 and np.all(direct | field | group(["shuffle"])))
    return dict(
        direct=direct,
        field=field,
        ordered=ordered,
        earlier=earlier,
        native=native,
        previous_nested=earlier & ordered,
        direct_nested=direct & ordered,
        learned=group(DIRECT),
        learned_nested=group(DIRECT) & ordered,
    )


def scores(predictions, fields, x):
    n = len(x)
    check(predictions.shape == (n, *MODEL_SHAPE) and x.shape == (n, len(fields)))
    a = predictions
    v = np.concatenate([a, a.mean(3, keepdims=True)], axis=3)
    f = v[..., 0]
    h = v[..., 1]
    stacked = np.stack([f + u * h if u is not None else h for u in ALPHA], axis=-1)
    votes = x[:, [fields.index("vote__" + k) for k in USE]]
    out = np.column_stack([stacked.reshape(n, -1), votes])
    check(out.shape == (n, 276) and np.isfinite(out).all())
    return out


def advance(source, dest, edge):
    check(edge.shape == (len(source), len(dest)))
    n = source.shape[1]
    parent = np.zeros((len(dest), n), "i")
    reward = np.full((len(dest), n), -np.inf)
    cols = np.arange(n)
    for j in range(len(dest)):
        keep = np.flatnonzero(edge[:, j])
        if not len(keep):
            continue
        lead = keep[source[keep].argmax(0)]
        reward[j] = source[lead, cols] + dest[j]
        parent[j] = lead
    return reward, parent


def decide(values, edges):
    first, middle, last = values
    m = first.shape[1]
    check(all(z.ndim == 2 and z.shape[1] == m and np.isfinite(z).all() for z in values))
    independent = np.column_stack([z.argmax(0) for z in values])
    a, b = edges
    v, p = advance(first, middle, a)
    w, q = advance(v, last, b)
    cols = np.arange(m)
    k = w.argmax(0)
    j = q[k, cols]
    i = p[j, cols]
    chosen = np.column_stack([i, j, k])
    check((a[i, j] & b[j, k]).all() and np.isfinite(w[k, cols]).all())
    check(np.all(w[k, cols] <= sum(z.max(0) for z in values) + 1.0e-10))
    return np.stack((chosen, independent), axis=1).reshape(2 * m, 3)


def route(layout, utility):
    check(utility.shape == (layout.ptr[-1], 276))
    out = []
    for i, edges in enumerate(layout.links()):
        slices = layout.ptr[i * 3 : i * 3 + 4]
        values = [utility[s:t] for s, t in zip(slices, slices[1:], strict=False)]
        take = decide(values, edges)
        out.append(np.vstack([take, layout.index[i]]))
    addresses = np.stack(out).astype("i2")
    check(addresses.shape == (len(layout.sizes), 772, 3))
    check((addresses >= 0).all() and (addresses < layout.sizes[:, None, :]).all())
    return addresses


def choose(config, values):
    # values are percent F1 and percent complete hits for the same observations.
    check(values.shape == (len(config), 3, 2) and np.isfinite(values).all())
    masks = designs(config)
    names = labels(config)
    best = values[masks["direct"]].max(0)
    out = []
    for kind in ("field", "direct"):
        allowed = masks[kind] & masks["ordered"]
        for goal, cols in (("joint", [0, 1]), ("answer", [0]), ("evidence", [1])):
            delta = (values - best)[:, :, cols]
            score = np.round(delta, 10)

            def order(i, score=score):
                return np.min(score[i]), np.mean(score[i]), -i

            j = max(np.flatnonzero(allowed), key=order)
            out.append(
                dict(
                    kind=kind,
                    goal=goal,
                    name=names[j],
                    index=j,
                    family=config[j].family,
                    choices=int(allowed.sum()),
                    references=int(masks["direct"].sum()),
                    worst=float(np.min(delta[j])),
                    average=float(np.mean(delta[j])),
                    answer=values[j, :, 0].mean(),
                    hit=values[j, :, 1].mean(),
                )
            )
    return out
