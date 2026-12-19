"""Verify the frozen public Laya Evidence v2 score releases. Downloads remain in tmp."""

import hashlib
import json
import lzma
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np

from experiments.clause_inference import write
from src.clause_data import CACHE, read

ROOT = CACHE / "laya"
SPEC = json.loads(Path(__file__).with_name("clean_sources.json").read_bytes())
MAGIC = b"LAYA-EVIDENCE-ARRAYS 1\n"


def get(name, fetch=False):
    item = SPEC["files"][name]
    dest = ROOT / (name + ".xz")
    if fetch and not dest.exists():
        url = f"https://raw.githubusercontent.com/{SPEC['repo']}/{SPEC['commit']}/{item['path']}"
        with urllib.request.urlopen(url, timeout=120) as r:
            raw = r.read(item["bytes"] + 1)
    else:
        raw = dest.read_bytes()
    if len(raw) != item["bytes"] or hashlib.sha256(raw).hexdigest() != item["sha256"]:
        raise ValueError(f"{name} digest differs from the release")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
    return lzma.decompress(raw)


def unpack(blob):
    # Read the released data format documented in laya_evidence/records.py.
    if not blob.startswith(MAGIC):
        raise ValueError("Check file type")
    pos = len(MAGIC)
    header = int.from_bytes(blob[pos : pos + 8], "little")
    if not 0 < header < len(blob) - pos - 8:
        raise ValueError("Header length")
    desc = json.loads(blob[pos + 8 : pos + 8 + header])
    pos += 8 + header
    columns = {}
    for col in desc["arrays"]:
        if col["dtype"] not in ("<i8", "|i1", "<f4", "<f8") or len(col["shape"]) != 1:
            raise ValueError("Column format changed")
        n = int(col["shape"][0])
        if n < 1 or n > 10000000:
            raise ValueError("Length mismatch")
        x = np.frombuffer(blob, dtype=col["dtype"], offset=pos, count=n)
        columns[col["name"]] = x
        pos += x.nbytes
    if pos != len(blob) or set(columns) != {"offsets", "p_sup", "p_con", "gold"}:
        raise ValueError("Unexpected columns")
    meta = desc["meta"]
    if meta["format"] != "claim_scores":
        raise ValueError("Missing header")
    return columns, meta


def array(name, book, answers):
    d, m = unpack(get(name))
    offset = d["offsets"]
    if not (offset[0] == 0 and offset[-1] == len(d["gold"]) == len(d["p_sup"]) == len(d["p_con"])):
        raise ValueError("Check column alignment")
    hit = np.zeros_like(answers.tag, dtype=int)
    support = np.empty(answers.marked.shape)
    contra = np.empty_like(support)
    y = {f"cnli:{book.name}:{j}": k for k, j in enumerate(book.identifiers)}
    for t, (key, topic) in enumerate(zip(m["doc_id"], m["claim_id"], strict=True)):
        i = y[key]
        j = book.keys.index(topic)
        hit[i, j] += 1
        r = book.rows[i]
        o = slice(offset[t], offset[t + 1])
        if not np.array_equal(d["gold"][o], answers.marked[r, j] * answers.tag[i, j]):
            raise ValueError(f"Mismatched annotations for {name} row {t}")
        support[r, j] = d["p_sup"][o]
        contra[r, j] = d["p_con"][o]
    if not np.all(hit == 1):
        raise ValueError("Incomplete statement panel")
    return support + contra, np.where(support >= contra, 1, 2), SPEC["files"][name]["tau"]


def shingles(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(words[k : k + 8]) for k in range(max(1, len(words) - 7))}


def overlap(book):
    ref = [
        (fold, i, shingles(t))
        for fold in ("train", "dev")
        for i, t in zip(read(fold).identifiers, read(fold).text, strict=True)
    ]
    seen = {}
    out = []
    for i, t in zip(book.identifiers, book.text, strict=True):
        words = shingles(t)

        def compare(record, words=words):
            n = len(record[2] & words)
            return n / (len(words) + len(record[2]) - n)

        k = max(range(len(ref)), key=lambda i: compare(ref[i]))
        p = compare(ref[k])
        origin, j, _ = ref[k]
        out.append(dict(doc=i, fold=origin, reference=j, jaccard=p, clean=int(p < 0.5)))
        if p >= 0.5:
            seen[f"cnli:test:{i}"] = dict(nearest=f"cnli:{origin}:{j}", jaccard=p)
    if set(seen) != set(SPEC["excluded"]):
        raise ValueError("Different exclusion list")
    for k, item in seen.items():
        other = SPEC["excluded"][k]
        if item["nearest"] != other["nearest"] or abs(item["jaccard"] - other["jaccard"]) > 1.0e-12:
            raise ValueError("Different nearest neighbor")
    return out


def run(download=False):
    b = read("test")
    answers = b.marks(release=True)
    split = overlap(b)
    write("clean_overlap", split)
    print("kept", sum(q["clean"] for q in split), len(split), flush=True)
    use = []
    for name in SPEC["files"]:
        blob = get(name, download)
        if name.startswith("used"):
            rows = json.loads(blob)
            assert len(rows) == len(b) and sorted(
                int(i["doc_id"].split(":")[-1]) for i in rows
            ) == sorted(b.identifiers)
            for item in rows:
                use.append(dict(batch=int(name[4:]), **item))
            continue
        scores, sign, tau = array(name, b, answers)
        print(name, len(scores.ravel()), np.isnan(scores).sum(), tau, flush=True)
        assert np.isin(sign, [1, 2]).all()
    write("clean_usage", use)


if __name__ == "__main__":
    run("download" in sys.argv)
