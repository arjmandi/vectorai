"""Keep the label-free QuALITY request archive local. Publish counts and checksums only."""

import csv
from pathlib import Path

from tokenizers import Tokenizer

from src.folio_data import (
    CLOSE,
    FOLDER,
    HEAD,
    KEEP_LEFT,
    KEEP_RIGHT,
    LETTERS,
    OPEN,
    ROOT,
    SPLITS,
    collect,
    data,
    digest,
    document,
    store,
    suffixes,
)


def main():
    encoder = Tokenizer.from_file(str(FOLDER / "tokenizer.json"))

    def encode(s):
        return encoder.encode(s, add_special_tokens=False).ids

    if [encode(s) for s in LETTERS] != [[32], [33], [34], [35]]:
        raise ValueError("Letter readout changed")
    rows = []
    seen = set()
    for split, (num, items) in SPLITS.items():
        cohort = collect(data(split))
        if (len(cohort), sum(len(q) for _, q in cohort)) != (num, items):
            raise ValueError("Wrong article counts")
        for i, (text, requests) in enumerate(cohort):
            identity = digest(text.encode())
            if identity in seen:
                raise ValueError("Article reused across splits")
            seen.add(identity)
            # Only the first file is opened by the writer.
            doc = document(text, encode)
            ids = doc["prefix"]
            free = encode(OPEN + HEAD)
            if (
                ids[: len(free)] != free
                or len(free) > KEEP_LEFT
                or len(ids) < KEEP_LEFT + KEEP_RIGHT + 1024
            ):
                raise ValueError("Cannot preserve the header")
            x = store(split, f"{i:03d}.doc", doc)
            tails = suffixes(text, requests, encode, ids)
            if any(
                free + tail != encode(OPEN + HEAD + q + CLOSE)
                for tail, (_, q) in zip(tails, requests, strict=True)
            ):
                raise ValueError("Unstable blank boundary")
            y = store(split, f"{i:03d}.queries", dict(tails=tails, free=free))
            z = store(split, f"{i:03d}.index", [k for k, _ in requests])
            rows.append(
                dict(
                    split=split,
                    article=i,
                    n=len(tails),
                    chars=len(text),
                    prefix=len(ids),
                    repeat=len(doc["repeat"]),
                    short=len(free),
                    ask=sum(map(len, tails)),
                    longest=max(map(len, tails)),
                    doc=x,
                    queries=y,
                    index=z,
                )
            )
        panel = [v for v in rows if v["split"] == split]
        print(
            split,
            len(panel),
            sum(v["n"] for v in panel),
            sum(v["prefix"] for v in panel),
            sum(v["ask"] for v in panel),
            flush=True,
        )
    with Path(ROOT / "results/folio_inputs.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
