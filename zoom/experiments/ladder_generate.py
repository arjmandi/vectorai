"""Unlabeled full-inventory input for a separate, prefix-cached generative comparison."""

import orjson
from tokenizers import Tokenizer

from src.data import CACHE, ROOT

from .common import write
from .ladder_data import MAIN
from .scidata import load

COUNTS = (33, 28, 22, 13)
REQUESTS = [
    "Give the main contribution in one concise sentence of at most 48 words.",
    "Summarize the main contributions of the paper in at most 112 words.",
    "Write a self-contained research abstract including motivation, approach and results in at most 224 words.",
    "In one natural sentence of about 20 words, state the key contribution as the researchers would describe it. Keep it under 48 words.",
    "Write the main contributions in the authors' voice as a concise list. Use about 100 words in total with a hard maximum of 112 words. Retain central conditions and evidence.",
    "Write the abstract in the authors' voice. Include the problem, method, important results, and any central qualification. Use about 180 words, at most 224 words.",
]


def inputs():
    t = Tokenizer.from_file(str(ROOT.parent / "bookfield/tmp/qwen/tokenizer.json"))
    t.no_padding()
    t.no_truncation()
    meta = []
    records = []
    for p, n in zip(MAIN, COUNTS, strict=True):
        group = load(p)
        assert len(group) >= n
        for row in group[:n]:
            assert "targets" not in row
            s = " ".join(row["sentences"])
            ids = t.encode(s, add_special_tokens=False).ids
            if len(ids) > 16384:
                s = t.decode(ids[:12288]) + "\n[... omitted ...]\n" + t.decode(ids[-4096:])
            prefix = (
                "Use only the supplied material. Preserve qualifications, scientific names and numbers. Return the requested summary alone, without headings or commentary.\n\nTitle: "
                + row["title"]
                + "\n\nText: "
                + s
                + "\n\n"
            )
            records.append(
                dict(
                    task="ladder",
                    kind="full",
                    item=row["id"],
                    prefix=prefix,
                    requests=REQUESTS,
                    limits=[110, 250, 475] * 2,
                )
            )
            meta.append(
                dict(
                    part=p,
                    id=row["id"],
                    words=len(s.split()),
                    tokens=len(ids),
                    truncated=int(len(ids) > 16384),
                )
            )
    assert len(set(m["item"] for m in records)) == sum(COUNTS)
    (CACHE / "gen_ladder_inputs.json").write_bytes(orjson.dumps(records))
    write("ladder_generate_cases", meta)
    print(len(meta), sum(v["tokens"] for v in meta), sum(v["truncated"] for v in meta), flush=True)


if __name__ == "__main__":
    inputs()
