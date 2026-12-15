"""Assemble the offline learned field calculator. Requires only NumPy."""

import json

import numpy as np

from .books import OUT
from .lab import LAB, table

FILE = OUT / "Vectorai-Field.html"
# Selected after examining the scores. These teach failure modes and are not a sample.
CASES = (
    (0, 7, 20, "Crossing curves"),
    (219, 2, 1, "A coarse grid misses two"),
    (454, 26, 23, "A persistent error"),
    (3621, 1, 2, "Largest model error"),
    (1, 1, 2, "A different first choice"),
)


def payload():
    with np.load(OUT / "harmonic-numbers.npz", allow_pickle=False) as z:
        law = {k: z[k].tolist() for k in ("a", "b", "d")}
        p, fee, paid = z["p"], z["fee"], z["paid"]
        assert p.shape == (10901, 33) and (law["a"] and min(law["a"]) > 0)
        assert tuple(z["sizes"][:3]) == (1570, 1595, 885)
        cases = []
        for i, site, other, label in CASES:
            cases.append(
                dict(
                    label=label,
                    index=i,
                    site=site - 1,
                    other=other - 1,
                    name=f"English · {i + 1}" if i < 1570 else f"GIS · {i + 1 - 3165}",
                    p=p[i].tolist(),
                    fee=fee[i].tolist(),
                    paid=paid[i].tolist(),
                )
            )
    with np.load(OUT / "brush/field.npz", allow_pickle=False) as z:
        assert sum(v.size for v in z.values()) == 6992
        w = {k: a.tolist() for k, a in z.items()}
    figures = []
    data = {t["method"]: t for t in table("brush") if t["panel"] == "forums"}
    for n in (1, 2, 4, 8, 16, 32, 64, 0):
        v = data["field" if n == 0 else f"left_{n}"]
        figures.append(
            dict(
                n=n,
                integration=float(v["quadrature_mae"]),
                model=float(v["mae"]),
                changes=int(float(v["winners"])),
                ndcg=100 * float(v["ndcg10"]),
            )
        )
    return dict(cases=cases, law=law, weights=w, figures=figures)


def render():
    page = (LAB / "field.html").read_text()
    for slot, path in [("STYLE", "field.css"), ("CORE", "field-core.js"), ("APP", "field-app.js")]:
        s = (LAB / path).read_text()
        assert "</script>" not in s and page.count("/*" + slot + "*/") == 1
        page = page.replace("/*" + slot + "*/", s)
    data = json.dumps(payload(), allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    assert page.count("/*DATA*/") == 1
    return page.replace("/*DATA*/", data.replace("<", "\\u003c"))


if __name__ == "__main__":
    FILE.write_text(render())
    print(FILE.name, FILE.stat().st_size, "bytes")
