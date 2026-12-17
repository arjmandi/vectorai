"""Fetch only the published tokenizer and static lookup table. No repository code."""

import subprocess

from src.data import CACHE
from src.guten import check
from src.radial import CACHE_DIR, HASH, PIN, Table
from src.voice_encoder import digest

HOME = CACHE / "radial"


def fetch():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for k, expected in HASH.items():
        p = CACHE_DIR / k
        if not p.exists():
            tmp = p.with_suffix(".pending")
            url = "https://huggingface.co/erikkaum/lattice-retrieval/resolve/" + PIN + "/" + k
            subprocess.run(
                ["curl", "-fsSL", "--retry", "3", "--max-time", "600", url, "-o", str(tmp)],
                check=True,
            )
            check(digest(tmp) == expected)
            tmp.replace(p)
        check(digest(p) == expected)
    return Table.load()


if __name__ == "__main__":
    print(PIN, fetch().weights.shape)
