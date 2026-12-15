"""Pin the authors' public beam-two weights and create the CPU reference and MLX interchange."""

import argparse
import hashlib
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "tmp/beam"
SOURCE = "https://huggingface.co/microsoft/deberta-v3-large/resolve/64a8c8eab3e352a784c658aef62be1662607476f/"
WEIGHTS = "https://drive.usercontent.google.com/download?export=download&confirm=t&id=1LkPpjGUJkTwotGL0Luomy9IfU_S63UJ8"
ASSETS = {
    "hotpot_beam2_retr.pt": "61d2cc8875a1ed29186530abf017308c1f229509b33f4a26332e768a5cc09858",
    "config.json": "ddec8b81d079d218ce9e54fc0af5d1d5937d6d53b5d42e70c1f251a1cebc830d",
    "tokenizer_config.json": "3f3978e0c036f2c2588cac34a6047cbb0af0b0dc1814254e291028529805496d",
    "spm.model": "c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd",
}


def fetch():
    FOLDER.mkdir(exist_ok=True, parents=True)
    for name, digest in ASSETS.items():
        dest = FOLDER / name
        f = dest if dest.exists() else dest.with_suffix(".part")
        if f != dest:
            subprocess.run(
                [
                    "curl",
                    "-fLsS",
                    "--retry",
                    "3",
                    "--max-time",
                    "1200",
                    "-o",
                    str(f),
                    WEIGHTS if name.endswith(".pt") else SOURCE + name,
                ],
                check=True,
            )
        with f.open("rb") as v:
            if hashlib.file_digest(v, "sha256").hexdigest() != digest:
                raise ValueError(f"Bad file digest for {name}")
        if f != dest:
            f.replace(dest)


def prepare():
    import torch
    from safetensors.torch import save_file
    from sentencepiece import SentencePieceProcessor
    from transformers import DebertaV2Config, DebertaV2Model
    from transformers.models.deberta_v2.modeling_deberta_v2 import make_log_bucket_position

    torch.set_num_threads(3)
    t = SentencePieceProcessor(model_file=str(FOLDER / "spm.model"))
    cfg = DebertaV2Config.from_pretrained(FOLDER, local_files_only=True)
    print(cfg.pos_att_type, cfg.share_att_key, flush=True)
    if isinstance(cfg.pos_att_type, str):
        cfg.pos_att_type = cfg.pos_att_type.split("|")
    weights = torch.load(
        FOLDER / "hotpot_beam2_retr.pt", map_location="cpu", weights_only=True, mmap=True
    )
    encoder = {
        k.removeprefix("encoder."): v
        for k, v in weights.items()
        if k.startswith("encoder.") and not k.endswith("position_ids")
    }
    heads = {k: v for k, v in weights.items() if k.startswith("hop")}
    assert len(encoder) == 390 and len(heads) == 4
    if not (FOLDER / "model.safetensors").exists():
        save_file({**encoder, **heads}, str(FOLDER / "model.safetensors"))
    with torch.device("meta"):
        model = DebertaV2Model(cfg)
    model.load_state_dict(encoder, strict=True, assign=True)
    # Position ids are a nonpersistent buffer. They are unused when inputs have no positional bias.
    model.embeddings.position_ids = torch.arange(512).reshape(1, -1)
    model.eval()
    bucket = make_log_bucket_position(torch.arange(-511, 512), 256, 512).to(torch.int64).numpy()
    np.save(FOLDER / "buckets.npy", bucket)
    data = {}
    with torch.no_grad():
        for j, length in enumerate([20, 96, 264, 506]):
            p = torch.arange(length)
            q = t.encode("Who reviews an evening collection point for library books")
            body = t.encode(
                "Library trialThe branch on the east side will collect the bags before six. " * 60
            )
            seq = [1, *q, *body][: length - 1] + [2]
            assert len(seq) == length
            ids = torch.tensor([seq, seq[: length - 12] + [2] + [0] * 11], dtype=torch.int64)
            mask = p[None, :] < torch.tensor([[length - 1], [length - 12]])
            state = model(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
            vals = [
                state @ heads[name + ".weight"].T + heads[name + ".bias"]
                for name in ["hop_classifier_layer", "hop_n_classifier_layer"]
            ]
            data[f"ids{j}"] = ids.numpy()
            data[f"mask{j}"] = mask.numpy()
            data[f"logits{j}"] = torch.stack(vals, dim=1).numpy()
            data[f"state{j}"] = state.numpy()
            print(length, data[f"logits{j}"][:, :, 1], flush=True)
    np.savez(FOLDER / "reference.npz", **data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch-only", action="store_true")
    args = p.parse_args()
    fetch()
    if not args.fetch_only:
        prepare()
