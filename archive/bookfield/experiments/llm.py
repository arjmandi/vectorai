"""Optional Apple Silicon control, isolated from the book code and training sources."""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

ROOT = Path(__file__).resolve().parents[1]


def main(task="field"):
    prompts = json.loads((ROOT / "data" / f"{task}_prompts.json").read_text())
    model, tok = load(str(ROOT / "tmp/qwen"))
    mx.random.seed(123)
    target = ROOT / "tmp" / f"{task}_new.json"
    sampler = make_sampler(temp=0.0)

    def run(prompt, length):
        inp = tok.apply_chat_template(
            [dict(role="user", content=prompt)],
            tokenize=True,
            add_generation_prompt=True,
            chat_template=(ROOT / "tmp/qwen/chat_template.jinja").read_text(),
        )
        return generate(model, tok, prompt=inp, max_tokens=length, sampler=sampler, verbose=False)

    print("Warmup", run("Reply with OK only.", 6), flush=True)
    records = []
    for i, rec in enumerate(prompts):
        start = time.perf_counter()
        ans = run(rec["prompt"], rec.get("limit", 224))
        elapsed = time.perf_counter() - start
        records.append(dict(row=i, answer=ans, seconds=elapsed))
        print(i, round(elapsed, 2), ans[:88].replace("\n", " "), flush=True)
        target.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
