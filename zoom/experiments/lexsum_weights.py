"""Pin public Multi-LexSum baselines. No training package or downloaded code is executed."""

from .fetch import CACHE, download, sha

WEIGHTS = {
    "tiny": (
        "allenai/pegasus-multi_lexsum-long-tiny",
        "b02eef098061c15969ac2d314a4d4b4c5b330448",
        "801eaa5257dcbd495035cc61f81bb58b3493aba847af2b9bdd213146f719e757",
    ),
    "short": (
        "allenai/bart-large-multi_lexsum-long-short",
        "71da23a77f34a090c74436527188b980e4242696",
        "49180afe909be7c1e94ea121e9080519e68d93175e493ee8510efda83318d9e1",
    ),
}


def fetch(level):
    hub, rev, checksum = WEIGHTS[level]
    home = CACHE / "accounts" / level
    base = f"https://huggingface.co/{hub}/resolve/{rev}/"
    for file in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "pytorch_model.bin",
    ]:
        target = download(base + file, home / file)
        digest = sha(target)
        print(level, file, target.stat().st_size, digest, flush=True)
        if file.endswith(".bin") and digest != checksum:
            raise ValueError("Invalid weight file")
    return home


if __name__ == "__main__":
    for key in ["tiny", "short"]:
        fetch(key)
