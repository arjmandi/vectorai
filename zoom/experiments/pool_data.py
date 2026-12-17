"""Pinned checkpoints. Fetch data only and verify before opening."""

import json
import subprocess

from src.data import CACHE
from src.guten import check
from src.pool import WRITERS
from src.voice_encoder import digest

HOME = CACHE / "pool"
ROOT = CACHE / "small_writers"
PINS = {
    "micro": ("TaylorAI/bge-micro-v2", "3edf6d7de0faa426b09780416fe61009f26ae589"),
    "bekko": ("hotchpotch/bekko-embedding-v1-a8m", "c721113d59a1d91b447450324f51c4b3332c924a"),
}
HASHES = {
    "micro": {
        "config.json": "86d7047bf568a9263c7020fb4950741b19b1df3de3539385d83d9e3df1e56c5b",
        "1_Pooling/config.json": "4fff808dd5634889dc20e89268de2b842b8ff4345519ecc5d71985cdaf124c5b",
        "tokenizer.json": "cb374d6bc042c22455946f4e09a89d29882a199fdaf8fb25be00dc8b8857a448",
        "model.safetensors": "792472b64c3ca1c725e55f6a9d2a58143d4ce6b3ffde05bf55bc8427cb3733c8",
    },
    "bekko": {
        "config.json": "950f344b034bb96a6ac3da045b1cd5ba037c08d8e4978471d407324622f8878e",
        "1_Pooling/config.json": "029891eaab443d10165e66e6f3d5d9008a16b712481f71ae7c938234e8fdeca1",
        "tokenizer.json": "8bd47075711f75a143d1b78e01a41cc65c1c591b00d3cfeffc23db07adce1392",
        "model.safetensors": "5db74812b69eb6c17845f5ecaab533e6e0816877fcf9639a25dd187862d0e885",
    },
}


def folder(k):
    return ROOT / PINS[k][0].split("/")[-1]


def fetch(k):
    repo, rev = PINS[k]
    dest = folder(k)
    for name, want in HASHES[k].items():
        target = dest / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".pending")
            url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
            subprocess.run(
                ["curl", "-fsSL", "--retry", "3", "--max-time", "600", url, "-o", str(tmp)],
                check=True,
            )
            check(digest(tmp) == want)
            tmp.replace(target)
        check(digest(target) == want)
    p = json.loads((dest / "1_Pooling/config.json").read_bytes())
    check(
        p["pooling_mode_mean_tokens"]
        and not any(
            v
            for a, v in p.items()
            if a.startswith("pooling_mode_") and a != "pooling_mode_mean_tokens"
        )
    )
    return dest


if __name__ == "__main__":
    for key in WRITERS:
        print(key, PINS[key], fetch(key).name)
