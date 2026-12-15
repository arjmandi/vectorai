"""Resolve only the public static weight tables and tokenizer configurations."""

import json
from pathlib import Path

from src.data import CACHE

from .fetch import download, sha

SOURCES = {
    "sse": (
        "RikkaBotan/stable-static-embedding-fast-retrieval-mrl-en-v2",
        "928b418b2741b7f7b1b557a53845ac88ad5054c4",
    ),
    "potion": ("minishlab/potion-retrieval-32M", "6fc8051fab2a1e0ee76689cf08c853792ac285e7"),
    "shimmer": ("minishlab/shimmer", "5340bba846fb05cd1f1b8f027f2659f5fdbf2f06"),
}
HOME = CACHE / "dictionaries"
MANIFEST = Path(__file__).with_name("dictionary_files.json")


def fetch():
    manifest = {}
    for title, (name, rev) in SOURCES.items():
        keys = ["tokenizer.json", "model.safetensors", "modules.json", "README.md"]
        if title != "sse":
            keys.append("config.json")
        for key in keys:
            url = f"https://huggingface.co/{name}/resolve/{rev}/{key}"
            path = download(url, HOME / title / key)
            manifest[f"{title}/{key}"] = dict(url=url, bytes=path.stat().st_size, sha256=sha(path))
            print(title, key, path.stat().st_size, flush=True)
    if MANIFEST.exists():
        if manifest != json.loads(MANIFEST.read_bytes()):
            raise ValueError("Check static tables")
    else:
        MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    fetch()
