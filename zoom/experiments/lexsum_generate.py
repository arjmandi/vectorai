"""Independent local L→T / L→S reference systems. Text stays in tmp/."""

import argparse
import hashlib
import json
import time
from pathlib import Path

LOCAL = Path(__file__).resolve().parents[1] / "tmp" / "accounts"


def stage(split):
    from .accounts_data import inputs

    # Model requests receive original inputs only. Missing-target flags only select rows.
    text = inputs()[0][split]
    for i, level in enumerate(("tiny", "short")):
        rows = [dict(index=j, text=x) for j, (x, ref) in enumerate(text) if ref[i]]
        (LOCAL / f"prompt_{level}_{split}.json").write_text(json.dumps(rows, ensure_ascii=False))
        print(level, split, len(rows), flush=True)


def requests(level, split, count):
    rows = json.loads((LOCAL / f"prompt_{level}_{split}.json").read_bytes())
    # Same deterministic order for documents present on both levels.
    rows.sort(key=lambda r: hashlib.sha256(("order:" + str(r["index"])).encode()).hexdigest())
    return rows[:count] if count else rows


def run(level, split, n, threads):
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForSeq2SeqLM, GenerationConfig

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    home = LOCAL / level
    rows = requests(level, split, n)
    start = time.perf_counter()
    model, info = AutoModelForSeq2SeqLM.from_pretrained(
        home, local_files_only=True, output_loading_info=True, weights_only=True
    )
    print({k: str(v)[:550] for k, v in info.items() if v}, flush=True)
    model.eval()
    spec = GenerationConfig.from_pretrained(home, local_files_only=True)
    t = Tokenizer.from_file(str(home / "tokenizer.json"))
    t.enable_truncation(1024)
    setup = time.perf_counter() - start
    print("ready", level, split, len(rows), setup, flush=True)
    output = LOCAL / f"hf_{level}_{split}.jsonl"
    prev = (
        {x["index"]: x for x in map(json.loads, output.read_text().splitlines())}
        if output.exists()
        else {}
    )
    with torch.inference_mode(), output.open("a") as out:
        for i, row in enumerate(rows):
            j = row["index"]
            if j in prev:
                continue
            start = time.perf_counter()
            ids = t.encode((getattr(model.config, "prefix", None) or "") + row["text"]).ids
            x = torch.tensor([ids], dtype=torch.long)
            y = model.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                generation_config=spec,
                use_cache=True,
            )
            codes = y[0].tolist()
            text = t.decode(codes, skip_special_tokens=True).strip()
            secs = time.perf_counter() - start
            print(
                level,
                split,
                i,
                j,
                len(ids),
                len(codes),
                len(text.split()),
                round(secs, 3),
                flush=True,
            )
            rec = dict(
                index=j,
                in_tokens=len(ids),
                out_tokens=len(codes) - 1,
                ids=codes,
                text=text,
                seconds=secs,
                setup=setup,
                threads=threads,
            )
            print(json.dumps(rec, ensure_ascii=False), file=out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("level", choices=["stage", "tiny", "short"])
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("--n", type=int)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    if a.level == "stage":
        stage(a.split)
    else:
        run(a.level, a.split, a.n, a.threads)
