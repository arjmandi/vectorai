"""Pin public small readers and check lexical and numerical parity."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from .fetch import CACHE, download, sha

HOME = CACHE / "slim"
CANDIDATES = json.loads(Path(__file__).with_name("slim_checks.json").read_bytes())


def fetch():
    for name, item in CANDIDATES.items():
        url = f"https://huggingface.co/{item['repo']}/resolve/{item['sha']}/"
        for k, (n, s) in item["files"].items():
            f = download(url + k, HOME / name / k)
            assert f.stat().st_size == n
            z = (
                sha(f)
                if len(s) == 64
                else hashlib.sha1(f"blob {n}\x00".encode() + f.read_bytes()).hexdigest()
            )
            if z != s:
                raise ValueError(f"Hash failure {name}/{k}")
        original = (CACHE / "reader" / "vocab.txt").read_text().splitlines()
        same = (HOME / name / "vocab.txt").read_text().splitlines() == original
        print(name, "same", same, flush=True)
        if not same:
            raise ValueError(f"Vocabulary mismatch {name}")


def prepare():
    import torch
    from safetensors.torch import load_file, save_file
    from tokenizers import BertWordPieceTokenizer
    from transformers import AutoConfig, AutoModelForQuestionAnswering

    torch.set_num_threads(1)
    t = BertWordPieceTokenizer(str(CACHE / "reader" / "vocab.txt"), lowercase=True)
    records = [
        ("Who delivers the letter?", "At four o’clock, Amir delivers the letter to Rose."),
        ("Which building did they open?", "After several revisions, the contract expired in June."),
        ("Who became secretary?", "The clerk was away. " * 46 + "Mina became secretary."),
        ("How much?", "Five pounds, rather than six."),
    ]
    t.enable_padding()
    y = t.encode_batch(records)
    ids = torch.tensor([v.ids for v in y])
    mask = torch.tensor([v.attention_mask for v in y])
    roles = torch.tensor([v.type_ids for v in y])
    for name in CANDIDATES:
        folder = HOME / name
        cfg = AutoConfig.from_pretrained(folder, local_files_only=True)
        if (folder / "model.safetensors").exists():
            w = load_file(folder / "model.safetensors")
        else:
            w = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
        net = AutoModelForQuestionAnswering.from_config(cfg)
        r = net.load_state_dict(w, strict=False)
        print(name, r, cfg.hidden_act, cfg.layer_norm_eps, flush=True)
        assert not r.missing_keys
        assert all(
            "pooler" in k or "position_ids" in k or "token_type_ids" in k for k in r.unexpected_keys
        )
        net.eval()
        with torch.inference_mode():
            v = net(input_ids=ids, attention_mask=mask, token_type_ids=roles)
            logit = torch.stack([v.start_logits, v.end_logits], dim=-1)
        np.savez(
            folder / "ref.npz",
            ids=ids.numpy(),
            mask=mask.numpy(),
            types=roles.numpy(),
            out=logit.numpy(),
        )
        # Keep a canonical local conversion separate from the downloaded original.
        cfg.pad_token_id = 0
        cfg.to_json_file(folder / "net.json", use_diff=False)
        save_file(
            {
                k.removeprefix(cfg.model_type + "."): v.detach().contiguous()
                for k, v in net.state_dict().items()
            },
            folder / "converted.safetensors",
        )
        del net, w


if __name__ == "__main__":
    for job in sys.argv[1:]:
        {"fetch": fetch, "prepare": prepare}[job]()
