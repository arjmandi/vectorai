"""Training-only counts of required and nominated source paragraphs."""

import numpy as np

from src.fragment_rank import marks
from src.vertex_study import verify

from .coincidence_fit import assets
from .common import write
from .role_views import Index, check, nomination, rows
from .volume_data import full, gold, titles


def prior():
    verify("ROLES-PRIOR.sha256", ("results/role_prior.csv",))
    data = rows("prior")
    m = np.zeros((5, 5), "i")
    for e in data:
        h = int(e["needed"])
        k = int(e["visible"])
        if not (1 <= h <= 4 and 0 <= k <= h):
            raise ValueError("Check count pairing")
        m[h, k] += int(e["n"])
    if m.sum() != sum(int(r["mapped"]) for r in rows("train")):
        raise ValueError("Missing training requests")
    return m


def main():
    check("train")
    verify("ROLES-SAMPLES.sha256")
    verify("ROLES-PRIOR-CODE.sha256")
    index = Index(["pairs"])
    table = []
    for b, item in zip(titles("train"), rows("train"), strict=True):
        if int(item["book"]) != b:
            raise ValueError("Changed ordering")
        ids, x = nomination(assets(b, ["combined"]), index, full(b)["questions"])
        keep, hit, needed = marks(gold(b), ids)
        visible = hit.sum(1)
        if (
            len(keep) != int(item["mapped"])
            or visible.sum() != int(item["visible"])
            or needed.sum() != int(item["required"])
            or (needed == visible).sum() != int(item["full"])
        ):
            raise ValueError("Mismatched training panel")
        for h in range(1, 5):
            for k in range(h + 1):
                table.append(
                    dict(book=b, needed=h, visible=k, n=int(np.sum((needed == h) & (visible == k))))
                )
    write("role_prior", table)


if __name__ == "__main__":
    main()
