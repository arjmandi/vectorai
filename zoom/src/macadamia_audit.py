"""Independent checks after a direct service closes. No learned quality proxy."""

import numpy as np

from . import macadamia as m
from . import mango, mint_rules, papaya_order, quince
from .cashew import HOME
from .cashew_grade import words
from .guten import check
from .macadamia_work import TRIALS, placement, program, verify
from .mango_replay import offers, paid
from .mint_grade import fixed_index
from .pansy import PRODUCT
from .quince import closing, winners


def path(stage, name, mode):
    check(stage in ("pilot", "check") and (name, mode) in TRIALS)
    return HOME / ("fixed_" + stage + "_" + name + "_" + mode + ".npz")


def validate(z, name, docs):
    n = len(z["ids"])
    i = np.arange(n)
    check(np.array_equal(z["plan"], program(name, n)))
    check(
        (z["ids"] >= 0).all()
        and (z["ids"] < len(docs)).all()
        and (np.diff(np.sort(z["ids"], axis=1), axis=1) > 0).all()
    )
    lead = z["p"].argmax(1)
    check(np.array_equal(lead, z["lead"]))
    compact = z["needed"]
    check((z["compact"][~compact] == -1).all() and (z["compact"][compact, 0] >= 0).all())
    check((z["reliability"][~compact] == 0).all())
    visit = z["order"] >= 0
    check((z["raw"][~visit] == 0).all() and (z["raw"][visit, 6] > 0).all())
    check(np.array_equal(z["raw"][:, :, 6].sum(1), z["tags"][:, 4]))
    slot = np.minimum(z["choice"], 1)
    take = z["choice"] == 2
    selected = np.where(take, lead, z["order"][i, slot])
    pos = np.where(take[:, None], z["compact"], z["raw"][i, slot, :2]).astype(int)
    verify(z["plan"], z, z["order"], pos, z["tags"][:, 3], z["choice"])
    check(np.array_equal(selected, z["tags"][:, 5]))
    expected = words(np.column_stack([z["ids"][i, selected], pos]), docs)
    check(np.array_equal(expected, z["tags"][:, :3]))
    for k, j in zip(*np.nonzero(visit), strict=True):
        page = docs[z["ids"][k, z["order"][k, j]]]
        a, b = z["raw"][k, j, :2].astype(int)
        check(0 <= a < b <= len(page) and page[a:b].strip() == page[a:b])
    return int(visit.sum()), int(compact.sum())


def originals(stage, docs):
    d = mango.reopen(stage)
    q = quince.reopen(stage)
    paths = papaya_order.reopen(stage)
    raw = paid(stage, d)[0]
    action = mint_rules.reopen(stage)
    n = len(d["ids"])
    i = np.arange(n)
    pos = offers(d, docs)[0, :, :, PRODUCT]
    reader = papaya_order.prob(q["source"][quince.NAMES.index("blend_75")])
    result = {}
    for k in m.FIXED:
        spec = m.Spec.of(k)
        visits = np.full((n, 2), -1, int)
        if k not in m.CONDITIONAL:
            a = quince.PROFILES.index((spec.source, spec.u, spec.v))
            order = q["order"][a]
            p = papaya_order.prob(q["source"][quince.NAMES.index(spec.source)])
            visits[:, : spec.calls] = order[:, : spec.calls]
            if spec.calls:
                w = q["premium"][quince.PREMIUMS.index((spec.u, spec.v))]
                val = closing(d["prior"], raw[spec.network], w)
                pick = winners(order, val)[0, :, spec.calls - 1].astype(int)
            else:
                pick = np.full(n, 8, int)
        else:
            p = reader
            a = 9 if k == m.SECOND else 7 if k == m.PEAK else 0
            visits[:, : spec.calls] = paths["order"][a, :, : spec.calls]
            if k == m.SECOND:
                pick = paths["win"][a, :, 1].astype(int)
            else:
                x, h, t = fixed_index(k)
                pick = action[x, h - 1, t].astype(int)
        leader = p.argmax(1)
        chosen = np.where(pick == 8, leader, pick)
        coords = pos[i, leader].copy()
        ix = i[pick != 8]
        if len(ix):
            coords[ix] = raw[spec.network, ix, pick[ix], :2]
        text = words(np.column_stack([d["ids"][i, chosen], coords]).astype(int), docs)
        result[k] = dict(order=visits, tag=text, rank=chosen, compact=pick == 8, lead=leader)
    return d["ids"], result


def compare(z, name, mode, index, expected, docs):
    billed, count = validate(z, name, docs)
    old = {key: np.empty_like(v) for key, v in expected[m.ONE].items()}
    for spec, i in placement(z["plan"]):
        for k, v in old.items():
            v[i] = expected[spec.number][k][i]
    rows = np.arange(len(index))
    check(billed == int((old["order"] >= 0).sum()))
    a = z["tags"][:, :3]
    b = old["tag"]
    taken = z["order"] >= 0
    check(np.array_equal(taken, old["order"] >= 0))

    def changes(t):
        return int((t[0] != t[1]).sum())

    live = z["ids"][rows[:, None], np.maximum(0, z["order"])]
    prior = index[rows[:, None], np.maximum(0, old["order"])]
    before = [docs[k][left:right] for k, left, right in b]
    after = [docs[k][left:right] for k, left, right in a]
    return dict(
        policy=name,
        mode=mode,
        n=len(rows),
        calls=billed,
        compact=count,
        ranked=changes((z["ids"], index)),
        leader=changes((z["lead"], old["lead"])),
        paid=changes((live[taken], prior[taken])),
        decision=changes((z["choice"] == 2, old["compact"])),
        source=changes((a[:, 0], b[:, 0])),
        location=int((a != b).any(1).sum()),
        words=sum(t != u for t, u in zip(before, after, strict=True)),
    )
