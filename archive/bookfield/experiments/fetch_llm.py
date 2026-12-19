"""Optional local language-model control. Only public model files are fetched."""

import hashlib
import json

from .sources import DATA, TMP, fetch

REPO = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
REV = "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"


def main():
    hashes = {}
    for name in [
        "config.json",
        "chat_template.jinja",
        "tokenizer_config.json",
        "tokenizer.json",
        "added_tokens.json",
        "merges.txt",
        "vocab.json",
        "special_tokens_map.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "model.safetensors",
    ]:
        path = TMP / "qwen" / name
        print(name, flush=True)
        if not path.exists():
            fetch(f"https://huggingface.co/{REPO}/resolve/{REV}/{name}", path)
        with path.open("rb") as f:
            hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
    d = dict(model=REPO, revision=REV, files=hashes)
    p = DATA / "llm.json"
    if p.exists() and json.loads(p.read_text()) != d:
        raise ValueError("model does not match")
    p.write_text(json.dumps(d, indent=2) + "\n")


if __name__ == "__main__":
    main()
