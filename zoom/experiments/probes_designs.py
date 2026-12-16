"""Exhaustive exact search for placements. No training examples or answers."""

from math import comb

from src.native import extension
from src.probes import (
    STARS,
    best,
    corner_counts,
    designs,
    eye,
    gradients,
    left,
    mm,
    norm,
    reduce,
    star,
    ternary,
)

from .common import write


def main():
    grid = []
    for label, bound, data in zip(
        ("all", "ordered"), (8, 10), extension("probes").sweep(), strict=True
    ):
        assert sum(data["ranks"]) == data["total"]
        assert sum(data["relative"]) == data["ranks"][-1]
        if label == "all":
            assert data["total"] == comb(81, 4)
        else:
            # Number of strict chains in the product of four 3-element chains.
            assert data["total"] == sum(
                (-1) ** j * comb(3, j) * comb(6 - j, 2) ** 4 for j in range(4)
            )
        question = gradients(tuple(map(ternary, data["equality"])))
        assert norm(best(question)) == bound and data["relative"][0] == 0
        row = dict(
            selection=label,
            sets=data["total"],
            representatives=data["orbits"],
            below=data["relative"][0],
            equal=data["relative"][1],
            above=data["relative"][2],
            bound=bound,
            witness=" ".join(map(str, data["equality"])),
        )
        print(row)
        grid.append(dict(**row, **{f"rank{k}": n for k, n in enumerate(data["ranks"])}))
    write("probes_grid", grid)
    corners = [corner_counts(k) for k in range(17)]
    assert sum(row["total"] for row in corners) == 2**16
    assert sum(row["identified"] for row in corners[:5]) == 0
    assert corners[5]["gain"] == 4 and corners[5]["optimal"] == 78
    write("probes_corners", corners)
    theory = []
    inverse = []
    for name, points in designs().items():
        a = gradients(points)
        rank = len(reduce(a)[0])
        p = left(a)
        assert mm(mm(p, a), p) == p and mm(mm(a, p), a) == a
        least = norm(p)
        robust = None
        if rank == 15:
            r = star(STARS, True) if name == "corners" else best(a)
            assert mm(r, a) == eye(15) and norm(r) <= least
            robust = norm(r)
            for s, w in enumerate(r, 1):
                inverse.append(
                    dict(
                        design=name,
                        mask=s,
                        radius=str(sum(map(abs, w))),
                        weights=" ".join(map(str, w)),
                    )
                )
        row = dict(
            design=name,
            sites=len(points),
            components=len(a),
            rank=rank,
            missing=15 - rank,
            least_exact=str(least),
            least=float(least),
            radius_exact=str(robust) if robust else "",
            radius=float(robust) if robust else "",
        )
        theory.append(row)
        print(name, rank, str(least), str(robust))
    write("probes_inverse", inverse)
    write("probes_designs", theory)


if __name__ == "__main__":
    main()
