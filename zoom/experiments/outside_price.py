"""Calibrate on tune only. Compare the exact same windows and acquired passage identities."""

from dataclasses import asdict

import numpy as np

from src.outside_data import WIDTHS
from src.outside_price import BASE, COUNTS, contrasts, purchased, select, tune
from src.vertex_study import verify

from .common import write
from .outside_fit import inputs
from .outside_read import CALIBRATE, READERS
from .outside_tables import Review, address, identity, read


def classify(r, width, reply):
    y = r.classes(width)
    z = reply.scores
    if np.any((z[:, :, 5:11] < 0) | (z[:, :, 5:11] > 1)):
        raise ValueError("Check endpoint forecasts")
    p = z[:, :, 5:11].reshape(*z.shape[:2], 3, 2).transpose(0, 1, 3, 2).astype(float)
    inside = 1 - p.sum(3)
    if np.any(inside < -1e-5):
        raise ArithmeticError("Invalid probability")
    p = np.concatenate([p, np.maximum(0, inside[:, :, :, None])], axis=3)
    p /= p.sum(3, keepdims=True)
    mask = y >= 0
    p = p[mask]
    y = y[mask]
    i = np.arange(len(y))
    truth = np.eye(4)[y]
    pred = p.argmax(axis=1)
    for k, target in enumerate(("absent", "left", "right", "inside", "both_sides", "all")):
        if k < 4:
            t = truth[:, k]
            z = p[:, k]
            choice = pred == k
        elif k == 4:
            t = truth[:, 1:3].sum(1)
            z = p[:, 1:3].sum(1)
            choice = (pred == 1) | (pred == 2)
        else:
            yield dict(
                event=target,
                n=len(y),
                actual=1,
                forecast=1,
                brier=((truth - p) ** 2).sum(1).mean(),
                loss=-np.log(p[i, y].clip(min=1e-15)).mean(),
                accuracy=(pred == y).mean(),
                called=1,
                recall="",
                precision="",
            )
            continue
        yield dict(
            event=target,
            n=len(y),
            actual=t.mean(),
            forecast=z.mean(),
            brier=((t - z) ** 2).mean(),
            loss=-np.log(np.where(t, z, 1 - z).clip(min=1e-15)).mean(),
            accuracy=(t == choice).mean(),
            called=choice.mean(),
            recall=choice[t == 1].mean() if t.any() else "",
            precision=t[choice].mean() if choice.any() else "",
        )


def acquired(r):
    yield "pointer", 0, 0, address(r.a)
    yield "full", 384, 12, r.orig
    for model in READERS:
        for w in WIDTHS:
            for depth, reply in read(r.panel, model, w).items():
                yield model, w, depth, reply


def performance(r, y, j, cols, reply, width, depth):
    i = r.i
    z = y[i, j]
    f = z[:, 1]
    paid = np.take_along_axis(y[:, :, 1], cols, axis=1).max(axis=1)
    any8 = y[:, :, 1].max(axis=1)
    if np.any(f > paid) or np.any(paid > any8):
        raise ArithmeticError("Unpurchased reply")
    eq = (reply.begin == r.orig.begin) & (reply.end == r.orig.end)
    price = (
        np.take_along_axis(r.money(width), cols, axis=1).sum(axis=1) if depth else np.zeros(len(i))
    )
    return dict(
        n=len(i),
        tokens=price.mean(),
        work=price.mean() * depth / 12,
        em=z[:, 0].mean(),
        f1=f.mean(),
        source=r.hit[i, j].mean(),
        ground=(r.hit[i, j] * f).mean(),
        same=eq[i, j].mean(),
        late=f[r.late].mean(),
        hard=f[r.hard].mean(),
        revised_hard=f[r.new].mean(),
        paid_best=paid.mean(),
        all_best=any8.mean(),
    )


def summarize(r, policy):
    a = r.a
    x = []
    pl = []
    obs = []
    trace = []
    effects = {}
    size = len(r.i)
    inventory = dict(
        panel=r.panel,
        n=size,
        groups=len(np.unique(r.cluster)),
        retrieved=int(r.hit.sum()),
        late=int(r.late.sum()),
        hard=int(r.hard.sum()),
        updated=int(r.new.sum()),
        changed=int((r.new != r.hard).sum()),
        first=int((r.order[:, 0] != r.old[:, 0]).sum()),
        different=int((r.order != r.old).any(1).sum()),
    )
    for kind, width, depth, reply in acquired(r):
        base = dict(panel=r.panel, kind=kind, width=width, depth=depth)
        y = r.full if kind == "full" else r.grade(reply)
        hit = r.hit
        same = (reply.begin == r.orig.begin) & (reply.end == r.orig.end)
        h = hit.sum()
        exposed = hidden = ""
        if 0 < width < 384:
            mask = r.classes(width)
            inside = (mask == 3).all(axis=2)
            hidden = (mask == 1).any(axis=2) | (mask == 2).any(axis=2)
            exposed = int(inside.sum())
            hidden = int(hidden.sum())
            if kind != "original":
                obs.extend(dict(**base, **v) for v in classify(r, width, reply))
        tr = dict(
            **base,
            correct_source=h,
            inside=exposed,
            hidden=hidden,
            em_if_source=y[hit, 0].mean(),
            f1_if_source=y[hit, 1].mean(),
            same_if_source=same[hit].mean(),
            support_if_source=(y[hit, 1] > 0).mean(),
            answers=identity(reply.begin, reply.end),
            grades=r.dump(kind, width, depth, y),
        )
        trace.append(tr)
        leader = a["head"][:, :, 2]
        for count in (1,) if kind == "pointer" else COUNTS:
            cols, data = purchased(r.order, count, a["prior"], leader, reply.scores)
            key = kind, width, depth, count
            if r.panel == "tune":
                policy[key] = tune(cols, data, y[:, :, 1], hit)
                pl.append(
                    dict(kind=kind, width=width, depth=depth, count=count, **asdict(policy[key]))
                )
            for rule, price in (("original", BASE), ("adjusted", policy[key])):
                j = select(cols, data, price)
                summary = performance(r, y, j, cols, reply, width, depth)
                x.append(dict(**base, count=count, rule=rule, **summary))
                if rule == "adjusted" and width == 48:
                    effects[kind, depth, count] = y[r.i, j, 1]
        print(r.panel, kind, width, depth, len(r.saved), flush=True)
    return x, pl, obs, trace, inventory, effects


def primary(effects, cluster):
    rows = []
    values = []
    for depth in (12, 7):
        for count in (1, 4):
            for other in ("average", "local", "plain", "original") if depth == 12 else ("average",):
                rows.append(dict(kind="decay", against=other, width=48, count=count, depth=depth))
                values.append(effects["decay", depth, count] - effects[other, depth, count])
    out = contrasts(np.column_stack(values), cluster)
    for row, (v, lo, hi, left, right) in zip(rows, out, strict=True):
        row.update(mean=v, lo=lo, hi=hi, lower=left, upper=right)
    return rows


def main():
    verify("OUTSIDE-PRICE-CODE.sha256")
    inputs(CALIBRATE)
    for kind in READERS:
        verify("OUTSIDE-READ-" + kind.upper() + ".sha256")
    policy = {}
    x = []
    obs = []
    trace = []
    inventory = []
    for panel in CALIBRATE:
        r = Review(panel)
        a, b, c, d, e, g = summarize(r, policy)
        x.extend(a)
        obs.extend(c)
        trace.extend(d)
        inventory.append(e)
        if panel == "tune":
            write("outside_prices", b)
        else:
            write("outside_effects", primary(g, r.cluster))
    write("outside_scores", x)
    write("outside_signals", obs)
    write("outside_grades", trace)
    write("outside_groups", inventory)


if __name__ == "__main__":
    main()
