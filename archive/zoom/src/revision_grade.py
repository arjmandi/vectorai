"""Score nested exposure, exact lists and calibration on separately held answers."""

import numpy as np

from .enumeration_metrics import measure, transitions
from .referral import audit
from .referral_grade import blend
from .revision_area import LEVELS, MID


def readout(menu, reference, surface):
    outputs = [menu.spans(t) for _, t in LEVELS]
    audit(surface, outputs)
    for (_, t), spans in zip(LEVELS, outputs, strict=True):
        if set(surface.names(spans)) != menu.decision(t):
            raise ArithmeticError("Wrong address")
    known = reference & menu.mapping.keys()
    exact = menu.counts(reference)
    if exact[1] < 1 - 1e-12 or exact[0] > min(exact[1], exact[2]) + 1e-12:
        raise ArithmeticError("Invalid integrated counts")
    exact[1] = max(1.0, exact[1])
    net = menu.value(reference)
    if not abs(net + menu.exposure.charge - exact[0]) < 1e-10:
        raise ArithmeticError("Wrong charge")
    # Include the target count, even if a name is missing from this menu.
    total = [
        *exact,
        net,
        menu.exposure.charge,
        len(menu.names),
        len(known),
        len(reference),
        int(known == reference),
    ]
    return dict(
        integrated=total,
        **{
            k: measure(surface, reference, spans)
            for (k, _), spans in zip(LEVELS, outputs, strict=True)
        },
    )


def records(menus, references, surfaces):
    rows = [readout(m, g, s) for m, g, s in zip(menus, references, surfaces, strict=True)]
    return {key: np.array([r[key] for r in rows], float) for key in rows[0]}


def summary(a, b, pay, tokens, extra, view="integrated"):
    values = blend(a, b, pay)
    t = values.sum(0)
    h, r, g = t[:3]
    counts = dict(
        n=len(a),
        reviewed=pay.sum(),
        passes=len(a) + extra * pay.sum(),
        input_tokens=tokens.sum() + extra * np.dot(tokens, pay),
        hits=h,
        returned=r,
        target=g,
        em_f1=2 * h / (r + g),
        precision=h / r,
        recall=h / g,
    )
    if view == "integrated":
        return dict(
            **counts,
            utility=t[3] / len(a),
            charge=t[4] / len(a),
            proposals=t[5],
            known=t[6],
            names=t[7],
            contained=t[8],
        )
    return dict(
        **counts,
        whole=t[5] / len(a),
        sets=t[5],
        answers=t[6],
        missing=t[8],
        spurious=t[9],
        blank=t[10],
        wrong_empty=t[11],
        shared=t[15],
        fixed=pay @ (b[:, 5] > a[:, 5]),
        lost=pay @ (b[:, 5] < a[:, 5]),
    )


def calibration(menus, gold):
    empty = []
    names = []
    for m, g in zip(menus, gold, strict=True):
        empty.append([m.e, not g])
        names.extend([[p, k in g] for k, p in m.mapping.items()])
    out = []
    for role, rows in (("empty", empty), ("candidate", names)):
        if not rows:
            continue
        p, y = np.array(rows, float).T
        bins = np.minimum(9, (p * 10).astype(int))
        ece = sum(abs((p - y)[bins == i].sum()) for i in range(10)) / len(rows)
        out.append(
            dict(
                role=role,
                n=len(p),
                prob=p.mean(),
                truth=y.mean(),
                brier=np.mean((p - y) ** 2),
                ece10=ece,
            )
        )
    return out


def benefit_table(old, new, gold, surfaces):
    targets = np.array([a.targets(b, y) for a, b, y in zip(old, new, gold, strict=True)])
    additions = np.array(
        [
            [r[k] for k in ("dropped", "moved", "new")]
            for r in (
                transitions(s, a.spans(MID), b.spans(MID))
                for s, a, b in zip(surfaces, old, new, strict=True)
            )
        ]
    )
    return np.column_stack((targets, additions))


def benefit_stats(actual, prob):
    def weighted(r):
        return np.dot(prob, r)

    return dict(
        paid=prob.sum(),
        estimated_value=weighted(actual[:, 0]),
        actual_gain=weighted(actual[:, 1]),
        improved=weighted(actual[:, 1] > 1e-10),
        damaged=weighted(actual[:, 1] < -1e-10),
        changed=weighted(actual[:, 2]),
        dropped=weighted(actual[:, 3]),
        moved=weighted(actual[:, 4]),
        new=weighted(actual[:, 5]),
    )
