"""Public inputs only. Weights and source datasets stay outside version control."""

import concurrent.futures
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tmp"
MODELS = {
    "sentencecheck": (
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    ),
    "ettin400": (
        "cross-encoder/ettin-reranker-400m-v1",
        "5dca36282a5d85f368d2544002513a29159b4c9e",
    ),
    "bge": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
    "ettin": ("cross-encoder/ettin-reranker-32m-v1", "b33e5ceb5110773ea9cf5e00c9bedc83a8c2afdd"),
    "msmarco": ("cross-encoder/ms-marco-MiniLM-L-6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
    "roberta": ("deepset/roberta-base-squad2", "adc3b06f79f797d1c575d5479d6f5efe54a9e3b4"),
    "reader": ("deepset/minilm-uncased-squad2", "934656cdda79824eabf503ed56e15c01ddbdbe3f"),
    "colbert": (
        "answerdotai/answerai-colbert-small-v1",
        "934fa8bb4ce2284f4c2baa232d81aca4d076fa5e",
    ),
    "static": (
        "sentence-transformers/static-retrieval-mrl-en-v1",
        "f60985c706f192d45d218078e49e5a8b6f15283a",
    ),
}
URLS = {
    **{
        f"lexsum-{part}.json": f"https://huggingface.co/datasets/allenai/multi_lexsum/resolve/055f5fa5300a5fdefb5b691c4d6c1e58f485b379/releases/v20220616/{part}.json"
        for part in ["train", "dev", "test"]
    },
    **{
        f"relic_{part}.json": f"https://drive.usercontent.google.com/download?export=download&confirm=t&id={id}"
        for part, id in [
            ("train", "1Flv4LmYw-uA3gD81Gu7gyuKbDsJiRBE_"),
            ("val", "1MztabDf5Um_YMkFzU8_ykwyQXCw0xZ36"),
            ("test", "1AkdnHxx6xdYRrt8AWtPNqKyEuc0C_Izu"),
        ]
    },
    **{
        filename: f"https://raw.githubusercontent.com/katherinethai/long_context_relic/dee7fce11cdec283dddf3bab7113ac0604f922a5/data/{filename}"
        for filename in ["long_context_relic_acl.csv", "relic_book_sentences_acl.json"]
    },
    **{
        f"hotpot_train{i}.parquet": f"https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/train-{i:05d}-of-00002.parquet"
        for i in [0, 1]
    },
    **{
        s + ".jsonl.gz": f"https://s3.us-east-2.amazonaws.com/mrqa/release/v2/dev/{s}.jsonl.gz"
        for s in ["NewsQA", "NaturalQuestionsShort", "TextbookQA"]
    },
    "adv.parquet": "https://huggingface.co/datasets/UCLNLP/adversarial_qa/resolve/c2d5f738db1ad21a4126a144dfbb00cb51e0a4a9/adversarialQA/validation-00000-of-00001.parquet",
    "v2.parquet": "https://huggingface.co/datasets/rajpurkar/squad_v2/resolve/3ffb306f725f7d2ce8394bc1873b24868140c412/squad_v2/validation-00000-of-00001.parquet",
    **{
        s + ".json": f"https://rajpurkar.github.io/SQuAD-explorer/dataset/{s}-v1.1.json"
        for s in ["train", "dev"]
    },
    **{
        f"qasper-{s}.tgz": f"https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-{s}-v0.3.tgz"
        for s in ["train-dev", "test-and-evaluator"]
    },
    **{
        f"sci{i}.parquet": f"https://huggingface.co/datasets/hanjang/SciZoom/resolve/29c6182a537b16f51ed6e28402c29348826b55d7/data/test-{i:05d}-of-00008.parquet"
        for i in range(8)
    },
    "hotpot.parquet": "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet",
}


def download(url, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        path = p.with_suffix(p.suffix + ".part")
        subprocess.run(
            ["curl", "-fsSL", "--max-time", "1100", "--retry", "2", url, "-o", str(path)],
            check=True,
        )
        if path.stat().st_size == 0:
            raise ValueError(p)
        path.replace(p)
    return p


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def one(key):
    if key in MODELS:
        hub, ref = MODELS[key]
        base = "https://huggingface.co/"
        files = json.loads(
            download(
                f"{base}api/models/{hub}/revision/{ref}", CACHE / (key + "-info.json")
            ).read_text()
        )
        assert files["sha"] == ref
        allowed = {
            "config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "vocab.txt",
            "vocab.json",
            "merges.txt",
            "special_tokens_map.json",
            "added_tokens.json",
            "model.safetensors",
            "config_sentence_transformers.json",
            "modules.json",
            "README.md",
            "artifact.metadata",
        }
        paths = [
            f["rfilename"]
            for f in files["siblings"]
            if f["rfilename"].split("/")[-1] in allowed
            and not f["rfilename"].startswith(("onnx", "openvino"))
        ]
        jobs = [(f"{base}{hub}/resolve/{ref}/{name}", CACHE / key / name) for name in paths]
    else:
        jobs = [(URLS[key], CACHE / key)]
    start = time.time()
    hashes = {}
    for url, path in jobs:
        print("fetch", path.relative_to(CACHE), flush=True)
        download(url, path)
        hashes[str(path.relative_to(CACHE))] = dict(
            url=url, sha256=sha(path), n=path.stat().st_size
        )
    print("done", key, round(time.time() - start, 1), flush=True)
    return hashes


def main(keys):
    p = ROOT / "sources.json"
    data = json.loads(p.read_text()) if p.is_file() else {}
    errors = []
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        calls = {pool.submit(one, k): k for k in keys}
        for job in concurrent.futures.as_completed(calls):
            try:
                for name, info in job.result().items():
                    if name in data and data[name] != info:
                        raise ValueError(name)
                    data[name] = info
            except Exception as e:
                errors.append((calls[job], str(e)))
                print("error", errors[-1], flush=True)
    p.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    main(sys.argv[1:] or list(MODELS) + list(URLS))
