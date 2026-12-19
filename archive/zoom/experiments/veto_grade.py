"""Check quoted segments independently of numerical forecast certificates."""

import numpy as np

from src.data import OUT
from src.guten import check
from src.guten_acquire import MENU
from src.velocity_store import check_seals
from src.veto import MODES, RATIOS

from .common import write
from .guten_data import catalog
from .guten_enroll import targets
from .guten_grade import review
from .guten_marks import labels
from .veto_views import arrays, load, save

PATH = OUT / "veto-grades.npz"


def grade():
    check_seals("VETO-VIEWS", "VETO-MARKS-CODE", "GUTEN-GRADE-CODE", "GUTEN-TEST-INSPECTION-HITS")
    v = load()
    reference = arrays(OUT / "guten-test-inspection-hits.npz")["hits"][
        :, :, MENU.index("choose_cap2")
    ]
    groups = labels("test")
    out = []
    stats = []
    for j, m in enumerate(catalog("test")):
        check(int(m["book"]) == v["books"][j])
        shelf, marks, task = targets(m, groups)
        scores, info = review(shelf, marks, task, v["start"][30 * j : 30 * j + 30])
        hit = scores["hits"]
        for i, k in enumerate(MODES):
            if RATIOS.get(k, (1, 1)) == (1, 1):
                check(np.array_equal(hit[:, i], reference[j]))
        out.append(hit)
        stats.append(dict(book=int(m["book"]), **info))
        print("checked", j + 1, m["book"], info["unique"])
    save(False, PATH, dict(hits=np.concatenate(out)))
    write("veto_screens", stats)


if __name__ == "__main__":
    grade()
