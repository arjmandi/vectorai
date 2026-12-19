"""Fixed new cross-title sample, constructed only on the writer and grader side."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from common import BOOKS, MINILM, ZOOM, digest, save_json, verify

ROOT = Path(__file__).resolve().parent
SOURCES = tuple(i for i in range(44) if i not in BOOKS)
SIZE = 6144
SPAN = (48, 112, 224)
HOME = ROOT / "prose"


def volume(i):
    return ZOOM / f"tmp/hop/volumes/source-{i}.json"


def manifest():
    row = dict(
        sources={str(i): digest(volume(i)) for i in SOURCES},
        encoder={p.name: digest(p) for p in sorted(MINILM.iterdir()) if p.is_file()},
        protocol=digest(ROOT / "prose.md"),
        calibration=[digest(ROOT / f"natural-train-{k}.json") for k in (0, 1)],
    )
    f = ROOT / "prose-inputs.json"
    if f.exists():
        assert json.loads(f.read_text()) == row
    else:
        save_json(f, row)
    return row


def tokenizer():
    tok = Tokenizer.from_file(str(verify(MINILM / "tokenizer.json")))
    tok.no_truncation()
    tok.no_padding()
    return tok


def bounds(text, offsets):
    begin, end = offsets[0][0], offsets[-1][1]
    words = [
        (m.start(), m.end())
        for m in re.finditer(r"\S+", text, flags=0)
        if begin <= m.start() and m.end() <= end
    ]
    # Exclude an incomplete final word at each quartile.
    starts, stops = np.array(words).T
    left, right = np.array(offsets).T
    spans = {w: [] for w in SPAN}
    for cutoff in (SIZE // 4, SIZE // 2, 3 * SIZE // 4, SIZE):
        j = stops.searchsorted(right[cutoff - 1], side="right")
        assert j >= max(SPAN)
        b = int(right.searchsorted(stops[j - 1], side="right"))
        for w in SPAN:
            a = int(left.searchsorted(starts[j - w]))
            assert 0 <= a < b <= cutoff
            spans[w].append((a, b))
    return spans


def swap(text, ids, offsets, tok):
    edits = []
    old = np.asarray(ids, dtype=np.int64)
    new = old.copy()
    # Standalone by Unicode word boundary. Check the exact surface and IDs.
    for i, (left, r) in enumerate(offsets):
        v = text[left:r].lower()
        if v not in ("not", "now"):
            continue
        if (left and re.match(r"\w", text[left - 1])) or re.match(r"\w", text[r : r + 1]):
            continue
        assert tok.token_to_id(v) == old[i]
        alt = "now" if v == "not" else "not"
        new[i] = tok.token_to_id(alt)
        edits.append((left, r, alt))
    assert len(edits) == np.sum(new != old)
    return new, edits


def excerpt(i, tok, hashes):
    f = verify(volume(i), hashes["sources"][str(i)])
    text = " ".join(json.loads(f.read_text())["docs"])
    enc = tok.encode(text, add_special_tokens=False)
    t = enc.ids
    begin = len(t) // 3
    ids = np.asarray(t[begin : begin + SIZE], dtype=np.int64)
    offsets = enc.offsets[begin : begin + SIZE]
    del t, enc
    assert len(ids) == SIZE
    new, edits = swap(text, ids, offsets, tok)
    # Re-tokenize the entire edited title to check every location, including edge cases.
    pieces = []
    a = 0
    for left, r, alt in edits:
        pieces.extend((text[a:left], alt))
        a = r
    edited = "".join(pieces) + text[a:]
    check = tok.encode(edited, add_special_tokens=False)
    np.testing.assert_array_equal(new, check.ids[begin : begin + SIZE])
    assert check.offsets[begin : begin + SIZE] == offsets
    detail = dict(
        source=i,
        group=35 if i == 37 else i,
        start=begin,
        excerpt_sha=hashlib.sha256(text[offsets[0][0] : offsets[-1][1]].encode()).hexdigest(),
        edits=len(edits),
        not_to_now=int(np.sum((ids != new) & (ids == tok.token_to_id("not")))),
    )
    return detail, (ids, new), bounds(text, offsets)


def encoder():
    import torch
    from transformers import AutoModel

    torch.set_num_threads(2)
    verify(MINILM / "model.safetensors")
    return AutoModel.from_pretrained(
        MINILM, local_files_only=True, attn_implementation="eager"
    ).eval()


def hidden(ids, tok, model):
    import torch

    windows = ids.reshape(-1, 96)
    a = np.full((len(windows), 1), tok.token_to_id("[CLS]"))
    b = np.full_like(a, tok.token_to_id("[SEP]"))
    x = torch.tensor(np.hstack((a, windows, b)))
    with torch.inference_mode():
        y = torch.cat(
            [
                model(input_ids=v, attention_mask=torch.ones_like(v)).last_hidden_state[:, 1:-1]
                for v in x.split(32)
            ]
        )
    return y.numpy().reshape(SIZE, 384).astype("f2").astype(float)


if __name__ == "__main__":
    hashes = manifest()
    tok = tokenizer()
    detail, pair, spans = excerpt(SOURCES[0], tok, hashes)
    print(detail, spans, flush=True)
    print("Teacher", hidden(pair[0], tok, encoder()).shape)
