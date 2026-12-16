"""Read the questions with the original membership rule. No answer grade enters the service."""

import numpy as np
import orjson
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from src.beacon import require
from src.beacon_record import PANELS, digest, read
from src.data import CACHE, key
from src.nearby import Streams

from .beacon_grade import single
from .nearby_data import subset
from .reader_replay import records
from .recovery_panels import PREVIOUS, RANGES, normalize

PROMPT = "Represent this sentence for searching relevant passages: "


def bare(name):
    data = orjson.loads((CACHE / (name + ".json")).read_bytes())["data"]
    return [
        [(item["id"], item["question"].strip()) for p in a["paragraphs"] for item in p["qas"]]
        for a in sorted(data, key=lambda a: key(a["title"]))
    ]


def questions():
    train = bare("train")
    used = {normalize(text) for block in train[:288] + bare("dev")[:48] for _, text in block}
    for panel in PREVIOUS:
        if panel not in ("v2", "adv"):
            continue
        values = pq.read_table(
            CACHE / (panel + ".parquet"), columns=["question"], use_threads=False
        )
        used.update(normalize(text) for text in values["question"].to_pylist())
    bank = {}
    for record in records("recovery_panels"):
        name = record["panel"]
        first, last = RANGES[name]
        rows = sorted(
            (key("live:" + i), i, text) for block in train[first:last] for i, text in block
        )
        kept = []
        for _, id_, text in rows:
            cleaned = normalize(text)
            if cleaned not in used:
                kept.append((id_, text))
                used.add(cleaned)
        require(
            len(kept) == int(record["fresh"])
            and key("\n".join(i for i, _ in kept[:10000])) == record["ordered_ids"],
            "Question membership changed",
        )
        bank[name] = [text for _, text in kept[:10000]]
    require(tuple(bank) == PANELS, "Missing collection")
    return bank


def streams(panel, y, queries):
    if panel not in PANELS:
        return subset(panel, y)
    row = single(panel)
    index = read(panel, "index", row)
    source = CACHE / f"recovery_live_{panel}_index_single" / "tokens.npz"
    require(digest(source) == row["token_sha"], "Token bank changed")
    t = Tokenizer.from_file(str(CACHE / "bge" / "tokenizer.json"))
    t.no_padding()
    t.enable_truncation(max_length=384)
    prefix = len(t.encode(PROMPT).ids) - 1
    strings = queries[panel]
    examples = t.encode_batch([PROMPT + strings[i] for i in index["requests"]])
    items = [x.ids[prefix:-1] for x in examples]
    qp = np.r_[0, np.cumsum(list(map(len, items)))]
    word = np.fromiter((k for seq in items for k in seq), dtype=np.int32, count=qp[-1])
    with np.load(source) as d:
        return Streams(word, qp, d["token"], d["ptr"], index["ids"]).verify(y, d["spans"])
