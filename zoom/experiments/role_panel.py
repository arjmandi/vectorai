"""Verify numerical observations before revealing source addresses for evaluation."""

import numpy as np

from src.edge_data import digest
from src.role_features import KEYS
from src.role_grade import Labels, PRIMARY, LAWS, visible
from src.role_policy import Posterior, displaced
from src.vertex_data import titles, TOTAL
from src.vertex_study import verify

from .role_prior import prior
from .role_score import file, validate
from .role_views import rows
from .volume_data import full, gold
from .word_limits import full_labels


def get(split):
    if split not in ("val", "test"):
        raise ValueError("Check input split")
    for item in ("ROLES-MENU", "ROLES-DECODER", "ROLES-PRIOR", "ROLES-" + split.upper()):
        verify(item + ".sha256")
    if split == "test":
        verify("ROLES-CHOICES.sha256")
    records = rows(split + "_records")
    if tuple(int(r["book"]) for r in records) != titles(split):
        raise ValueError("Check editions")
    items = []
    for r in records:
        b = int(r["book"])
        path = file(b)
        if digest(path) != r["sha256"] or int(r["changed"]) or float(r["delta"]) > 1e-6:
            raise ValueError("Mismatch with previously scored addresses")
        n = int(r["n"])
        with np.load(path, allow_pickle=False) as t:
            out = {k: t[k] for k in ("ids", "words", "role_faces", *KEYS)}
            validate(t, n, int(r["docs"]))
        items.append(dict(**out, title=np.full(n, b)))
    if sum(len(r["title"]) for r in items) != TOTAL[split][0]:
        raise ArithmeticError("Wrong number of questions")
    return {k: np.concatenate([t[k] for t in items]) for k in items[0]}


def labels(data, split):
    observed = []
    target = []
    available = []
    unique = []
    for b in titles(split):
        raw = full(b)
        y = gold(b)
        grade = full_labels(raw, y)
        use = data["title"] == b
        ids = data["ids"][use]
        np.testing.assert_array_equal(grade["words"][ids], data["words"][use])
        np.testing.assert_array_equal(grade["needed"], np.asarray(y["hops"]))
        observed.append(np.take_along_axis(grade["hits"], ids, axis=1))
        target.append(grade["needed"])
        for row in y["target"]:
            choices = [y["aligned"][k] for k in row]
            available.append(all(len(t) > 0 for t in choices))
            unique.append(
                all(len(t) == 1 for t in choices) and len({t[0] for t in choices}) == len(row)
            )
    hits = np.vstack(observed)
    count = np.concatenate(target)
    unique = np.array(unique)
    result = Labels(
        data["title"], count, np.array(available), unique, hits, visible(hits, unique)
    ).validate()
    if split == "test":
        masks = result.populations()
        if (masks["primary"].sum(), masks["four"].sum()) != (1861, 480):
            raise ArithmeticError("Different eligibility rules")
    return result


def law(data, pair, name):
    if name not in LAWS:
        raise ValueError("Unknown law")
    t, beta = pair
    return Posterior(
        data[PRIMARY],
        data["role_faces"],
        t,
        beta,
        prior(),
        displaced(data["ids"]) if name == "broken" else None,
    )


def settings():
    verify("ROLES-CHOICES.sha256", ("results/role_choices.csv", "results/role_laws.csv"))
    a = rows("choices")
    b = rows("laws")
    return a, {r["law"]: (float(r["T"]), float(r["beta"])) for r in b}
