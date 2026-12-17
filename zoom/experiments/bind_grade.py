"""Grade the exact displayed characters, preserving cuts across source passages."""

import numpy as np

from src.bind import check
from src.data import OUT
from src.velocity_store import check_seals

from .bind_views import SHAPE, records, save
from .guten_data import catalog
from .guten_enroll import targets
from .guten_marks import labels, verify_window


def grade():
    check_seals("BIND-VIEWS", "BIND-MARKS-CODE", "GUTEN-MATCH")
    d = records()
    truth = labels("test")
    out = np.zeros(SHAPE, dtype=bool)
    y = d["coords"].tolist()
    t = 0
    rows = []
    for i, m in enumerate(catalog("test")):
        shelf, marks, task = targets(m, truth)
        check([int(m["book"]), shelf.n] == d["books"][i].tolist())
        reads = characters = words = runs = 0
        for j in range(len(marks)):
            terms = {}
            a = out[i, j].reshape(-1)
            for k, c in enumerate(d["pieces"][i, j].ravel().tolist()):
                shown = False
                for lft, rgt in y[t : t + c]:
                    key = lft, rgt
                    if key not in terms:
                        terms[key] = verify_window(shelf, lft, rgt, marks[j], task.spans[j])
                        for *_, text in shelf.window(lft, rgt):
                            characters += len(text)
                            words += len(text.split())
                    shown |= terms[key]
                runs += c
                t += c
                a[k] = shown
            reads += len(terms)
        rows.append(
            dict(
                book=m["book"],
                views=out[i].size,
                runs=runs,
                unique=reads,
                words=words,
                characters=characters,
            )
        )
        print(i + 1, m["book"], t, reads, flush=True)
    check(t == len(y))
    with (OUT / "bind-grades.npz").open("xb") as f:
        np.savez_compressed(f, hits=out)
    save("screens", rows)
    print("verified", out.size, t, flush=True)


if __name__ == "__main__":
    grade()
