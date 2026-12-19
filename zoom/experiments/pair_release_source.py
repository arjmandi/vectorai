"""Pin public inputs and validate array order before opening the local reader outputs."""

import hashlib
import sys
import urllib.request

from src.pair_release import CACHE, PRIVATE, emit, require
from src.velocity_store import check_seals

REPO = "https://raw.githubusercontent.com/canghongjian/beam_retriever/902980bfb5bd47a963569ab9c3621fd5ae81204a/results/retrieval/"
HF = "https://huggingface.co/datasets/"
SOURCES = (
    (
        PRIVATE / "hotpot.json",
        REPO + "hotpot_pred_best_retr.json",
        "07e4d1c3bb75f9be87f26910d1cb4d350092e104e9ea085df6708176055d7e4c",
        "030c5f972311b2a1b78f756c877f633fcd6563e4",
    ),
    (
        PRIVATE / "musique.json",
        REPO + "musique_pred_best.json",
        "968a944db3408bd2538d9bb7af80c0e5c48e43fb9e758483d761616599ea3d38",
        "2ba723720aec2588b5b98fdafee219fc126f84bd",
    ),
    (
        CACHE / "hotpot.parquet",
        HF
        + "hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet",
        "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
        "",
    ),
    (
        PRIVATE / "distractor.json",
        HF
        + "namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json",
        "e3da074df24e8369009918aa5cdbdd254dadcde4c63f7569d36afd6f2268caa8",
        "",
    ),
    (
        PRIVATE / "distractor2.json",
        HF
        + "RAGLAB/data/resolve/83ec19575bcf252a53a82f68eda4a8921924ca45/eval_datasets/HotPotQA/hotpot_dev_distractor_v1.json",
        "4e9ecb5c8d3b719f624d66b60f8d56bf227f03914f5f0753d6fa1b359d7104ea",
        "",
    ),
    (
        CACHE / "musique.jsonl",
        HF
        + "dgslibisey/MuSiQue/resolve/c8f4f8c9465fb69d31a8eae894c3fd509c4ca321/musique_ans_v1.0_dev.jsonl",
        "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b",
        "",
    ),
)


def receipts(fetch=False):
    for path, url, digest, blob in SOURCES:
        if fetch and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(url, timeout=120) as r:
                body = r.read(100_000_000)
            require(hashlib.sha256(body).hexdigest() == digest, url)
            with path.open("xb") as f:
                f.write(body)
            del body
        b = path.read_bytes()
        require(hashlib.sha256(b).hexdigest() == digest, path)
        if blob:
            h = hashlib.sha1(f"blob {len(b)}\0".encode() + b, usedforsecurity=False)
            require(h.hexdigest() == blob, path)
        yield dict(file=path.name, url=url, size=len(b), sha256=digest, git_blob=blob)
        del b


if __name__ == "__main__":
    (action,) = sys.argv[1:]
    require(action in ("export", "verify", "fetch"))
    check_seals("PAIR-RELEASE-PLAN", "PAIR-RELEASE-SOURCE-CODE")
    emit("sources", receipts(action == "fetch"), "export" if action == "export" else "verify")
    print(action, len(SOURCES), "sources verified")
