"""Fetch the original verified public DensePhrases binary and convert weights once."""

from .fetch import CACHE, download, sha

PHRASE = "https://huggingface.co/princeton-nlp/densephrases-multi-query-sqd/resolve/a4d826ab92fdab03af5c5401a91e7aec47e7b0f8/"
BASE = "https://huggingface.co/google-bert/bert-base-cased/resolve/cd5ef92a9fb2f889e972770a36d4ed042daf221e/"
CHECK = "a3adda2ec4ca1eaa5d5ad464f3bef5f9370c3b2bbd07a31e1e1d0d5d03c8ead9"


def main():
    path = download(PHRASE + "pytorch_model.bin", CACHE / "densephrases.bin")
    if sha(path) != CHECK:
        raise ValueError("DensePhrases digest mismatch")
    import torch
    from safetensors.torch import save_file

    x = torch.load(path, map_location="cpu", weights_only=True)
    print(list(x)[:3], list(x)[-3:], flush=True)
    for sub in ["query_start", "query_end", "phrase"]:
        folder = CACHE / sub
        folder.mkdir(exist_ok=True)
        download(BASE + "tokenizer.json", folder / "tokenizer.json")
        download(PHRASE + "config.json", folder / "config.json")
        subweights = {
            k.removeprefix(sub + "_encoder."): v
            for k, v in x.items()
            if k.startswith(sub + "_encoder.")
        }
        if sub == "phrase":
            subweights.update({k: v for k, v in x.items() if k.startswith("filter_linear.")})
        if len(subweights) < 190:
            raise ValueError(sub)
        save_file(subweights, folder / "model.safetensors")
        print(sub, len(subweights), flush=True)


if __name__ == "__main__":
    main()
