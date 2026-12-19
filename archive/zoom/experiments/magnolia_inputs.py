"""Download pinned model files, then check every unlabeled question independently."""

import subprocess
import sys

from tokenizers import Tokenizer

from src.azalea import shortlist
from src.data import CACHE, RESULTS
from src.guten import Shelf
from src.magnolia import inputs as calls
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .azalea_inputs import inventory
from .common import write
from .guten_capture import load
from .guten_data import inputs, require

MODEL = CACHE / "flan-small"
STORE = CACHE / "magnolia"
PIN = "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"
FILES = {
    "config.json": "439aa0fecf5a5546a1def68b1fc45e538e2c94528ce805378daf091e2bf6e4de",
    "model.safetensors": "495fa51e204676f1a857a9fc13c4c89f3f5ba9f480b898cebca02add25e6d749",
    "special_tokens_map.json": "5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f",
    "spiece.model": "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86",
    "tokenizer.json": "fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a",
    "tokenizer_config.json": "fcde0f79bffda3688119c94330866a8fbf8de20ae65a8c492c9bd47c704655a0",
}


def tokenizer(fetch=False):
    MODEL.mkdir(exist_ok=True, parents=True)
    for k, s in FILES.items():
        dest = MODEL / k
        if not dest.exists() and fetch:
            p = dest.with_suffix(".partial")
            url = "https://huggingface.co/google/flan-t5-small/resolve/" + PIN + "/" + k
            subprocess.run(
                ["curl", "-LfsS", "--retry", "3", "--max-time", "300", "-o", str(p), url],
                check=True,
            )
            require(digest(p) == s, k)
            p.replace(dest)
        require(digest(dest) == s, k)
    t = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    t.no_padding()
    t.no_truncation()
    return t


def build(m, r, t):
    signature, d = load(m, r["models"])
    require(signature["book"]["sha"] == r["sha"])
    book = inputs(m)
    shelf = Shelf.build(book.chunks)
    keep = shortlist(d)
    jobs = calls(shelf, book.questions, d, keep, t)
    require(len(jobs) == 240)
    row = dict(
        book=m["book"],
        split=m["split"],
        input=m["input"],
        source=r["sha"],
        model=FILES["model.safetensors"],
        questions=len(book.questions),
        calls=len(jobs),
        words=sum(c.right - c.left for c in jobs),
        tokens=sum(len(c.ids) for c in jobs),
        prefill=max(len(c.ids) for c in jobs),
        teacher=sum(len(c.question) for c in jobs),
        length=max(len(c.question) for c in jobs),
        spaces=sum(c.spaces for c in jobs),
        shared=sum(c.shared for c in jobs),
        missing=sum(c.missing for c in jobs),
        unknown=sum(c.ids.count(2) for c in jobs),
        rare=sum(c.question.count(2) for c in jobs),
    )
    return jobs, row, keep


def main(fetch):
    check_seals("MAGNOLIA-PLAN", "MAGNOLIA-INPUT-CODE")
    require(not (RESULTS / "magnolia_inputs.csv").exists())
    t = tokenizer(fetch)
    meta, receipts = inventory()
    out = []
    for m in meta:
        _, r, _ = build(m, receipts[m["book"]], t)
        out.append(r)
        print(len(out), m["book"], r["prefill"], r["missing"], r["shared"], flush=True)
    write("magnolia_inputs", out)


if __name__ == "__main__":
    main("--fetch" in sys.argv)
