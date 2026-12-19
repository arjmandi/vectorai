"""Export original records for the independent CPU pass. No labels are copied."""

import csv
import json
import sys

from tokenizers import BertWordPieceTokenizer, Tokenizer

from src.data import CACHE, RESULTS, squad


def write(names):
    t = Tokenizer.from_file(str(CACHE / "bge/tokenizer.json"))
    t.no_padding()
    t.no_truncation()
    v = BertWordPieceTokenizer(str(CACHE / "reader/vocab.txt"), lowercase=True)._tokenizer
    assert t.get_vocab() == v.get_vocab()
    root = CACHE / "aperture"
    root.mkdir(exist_ok=True)
    records = []
    for name in names:
        panel = squad(name)
        (root / f"{name}.json").write_text(json.dumps({"doc": panel.docs, "query": panel.queries}))
        for label, text in [("doc", panel.docs), ("query", panel.queries)]:
            mismatch = 0
            meta = 0
            for i in range(0, len(text), 384):
                x = t.encode_batch(text[i : i + 384])
                y = v.encode_batch(text[i : i + 384])
                mismatch += sum(a.ids != b.ids for a, b in zip(x, y, strict=True))
                meta += sum(a.offsets != b.offsets for a, b in zip(x, y, strict=True))
            records.append(
                dict(
                    name=name,
                    side=label,
                    n=len(text),
                    id_differences=mismatch,
                    offset_differences=meta,
                )
            )
            print(records[-1], flush=True)
    with (
        RESULTS / ("aperture_tokens_adv.csv" if list(names) == ["adv"] else "aperture_tokens.csv")
    ).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    write(sys.argv[1:])
