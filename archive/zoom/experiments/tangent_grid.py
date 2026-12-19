from collections import defaultdict

from src.tangent import features, response
from src.tangent_data import BOOKS, FOLDER, HEADS, head, load, original, questions
from src.tangent_grid import aggregate, chart

from .common import write


def main():
    data = questions()
    full = []
    for strength in (1, 2):
        all_rows = defaultdict(list)
        for book in BOOKS:
            rows = defaultdict(list)
            for h in range(HEADS):
                mem = load(FOLDER / f"{book}-{h:02}-128.npz")["field"]
                q = strength * head(data.q, h)
                target = response(q, original(book, h), 64)
                p = features(q, mem)[0]
                out = chart(q, mem, p, target.y)
                for k, v in out.items():
                    rows[k].append(v)
                    all_rows[k].append(v)
            full.extend(
                dict(book=book, strength=strength, method=k, **aggregate(v))
                for k, v in rows.items()
            )
            print("done", strength, book, flush=True)
        for k, r in all_rows.items():
            summary = dict(book="all", strength=strength, method=k, **aggregate(r))
            full.append(summary)
            print(k, *[round(summary[z], 7) for z in ("solver", "source", "max_tv", "squarings")])
    write("tangent_resolution", full)


if __name__ == "__main__":
    main()
