"""Freeze whole narrative chapters and the external query encoder."""

import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TMP = ROOT / "tmp"
TMP.mkdir(exist_ok=True)
BOOKS = {
    "alice": ("lewis-carroll_alices-adventures-in-wonderland", 12),
    "oz": ("l-frank-baum_the-wonderful-wizard-of-oz", 24),
    "wild": ("jack-london_the-call-of-the-wild", 7),
    "glass": ("lewis-carroll_through-the-looking-glass", 12),
}


def fetch(url, dest):
    if not dest.is_file():
        dest.parent.mkdir(exist_ok=True, parents=True)
        temp = dest.with_suffix(dest.suffix + ".partial")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "--max-time", "600", url, "-o", str(temp)], check=True
        )
        temp.rename(dest)
    return dest.read_bytes()


def plain(s):
    s = s.replace("\u00ad", "").replace("\u2060", "").replace("\ufeff", "").replace("\u200b", "")
    return " ".join(s.split())


def story(book, repo, n):
    chapters = []
    part_hashes = []
    for i in range(1, n + 1):
        url = f"https://raw.githubusercontent.com/standardebooks/{repo}/master/src/epub/text/chapter-{i}.xhtml"
        payload = fetch(url, TMP / book / f"{i}.xhtml")
        part_hashes.append(hashlib.sha256(payload).hexdigest())
        element = ET.fromstring(payload)
        title = plain("".join(element.find(".//{*}title").itertext()))
        paras = []

        def extract(node, paras=paras):
            tag = node.tag.rsplit("}", 1)[-1]
            if tag in (
                "hgroup",
                "h1",
                "h2",
                "h3",
                "head",
                "figure",
                "footer",
                "header",
                "figcaption",
            ):
                return
            if tag in ("p", "li", "td"):
                s = plain("".join(node.itertext()))
                if s:
                    paras.append(s)
            else:
                for child in node:
                    extract(child)

        extract(element)
        if not paras:
            raise ValueError(url)
        chapters.append(dict(number=i, title=title, paragraphs=paras))
    path = DATA / (book + ".json")
    encoded = (json.dumps(chapters, ensure_ascii=False, indent=1) + "\n").encode()
    if path.exists() and path.read_bytes() != encoded:
        raise ValueError(f"New extraction differs from the frozen source for {book}")
    path.write_bytes(encoded)
    print(
        book,
        len(chapters),
        sum(len(s.split()) for c in chapters for s in c["paragraphs"]),
        flush=True,
    )
    return dict(
        repository="https://github.com/standardebooks/" + repo,
        chapters=n,
        source_sha256=part_hashes,
        text_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def model():
    names = [
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.txt",
        "special_tokens_map.json",
        "model.safetensors",
    ]
    identifier = "sentence-transformers/all-MiniLM-L6-v2"
    hashes = {}
    for name in names:
        url = f"https://huggingface.co/{identifier}/resolve/main/{name}"
        hashes[name] = hashlib.sha256(fetch(url, TMP / "minilm" / name)).hexdigest()
    return dict(model=identifier, files=hashes)


def main():
    DATA.mkdir(exist_ok=True)
    record = dict(encoder=model(), books={k: story(k, *v) for k, v in BOOKS.items()})
    target = DATA / "sources.json"
    if target.exists() and json.loads(target.read_text()) != record:
        raise ValueError("sources differ from frozen snapshot")
    target.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
