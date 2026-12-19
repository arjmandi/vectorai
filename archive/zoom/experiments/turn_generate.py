"""Greedy answers with an exact one-path cache and no retained generated tokens."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from src.prefix_order import prefix
from src.turns import formatted

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT.parent / "bookfield/tmp/qwen"
BASE = ROOT / "tmp/turns"


def load_work(task):
    data = (BASE / (task + "-inputs.json")).read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def encode(tok, template, text):
    return tok.apply_chat_template(
        [dict(role="user", content=text)],
        tokenize=True,
        add_generation_prompt=True,
        chat_template=template,
    )


def audit(task):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(FOLDER), local_files_only=True)
    template = (FOLDER / "chat_template.jinja").read_text()
    rows, digest = load_work(task)
    count = 0
    for row in rows:
        for t in row["turns"]:
            prev = ()
            for user, (length, kept) in zip(t["users"], t["lengths"], strict=True):
                ids = encode(tok, template, user)
                expected = tok.encode(formatted(user), add_special_tokens=False)
                assert expected == ids
                actual = 0 if t["role"] == "cold" else min(prefix(prev, ids), len(ids) - 1)
                if length != len(ids) or kept != actual:
                    raise ValueError(f"{row['item']} {t['role']} wrong cached charges")
                count += 1
                prev = ids
    print("verified", task, len(rows), count, digest, flush=True)


def run(tasks):
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    from .generate import check

    check()
    mx.random.seed(7831)
    t0 = time.perf_counter()
    model, tok = load(str(FOLDER))
    template = (FOLDER / "chat_template.jinja").read_text()
    sampler = make_sampler(temp=0.0)
    mx.synchronize()
    setup = time.perf_counter() - t0
    print("setup", setup, flush=True)

    def serve(turn, limit=80):
        role = turn["role"]
        prev = ()
        cache = None
        results = []
        for i, (text, (length, kept)) in enumerate(
            zip(turn["users"], turn["lengths"], strict=True)
        ):
            mx.synchronize()
            start = time.perf_counter()
            ids = encode(tok, template, text)
            hit = 0 if role == "cold" else min(prefix(prev, ids), len(ids) - 1)
            assert len(ids) == length and hit == kept
            before = 0
            dropped = 0
            if hit:
                before = cache[0].offset
                dropped = before - hit
                if dropped < 0 or (dropped and trim_prompt_cache(cache, dropped) != dropped):
                    raise RuntimeError("Cannot restore prompt")
                if any(c.offset != hit for c in cache):
                    raise RuntimeError("Mismatched cache layers")
            else:
                cache = make_prompt_cache(model)
            prev = ids
            prepare = time.perf_counter() - start
            pieces = []
            first = None
            for z in stream_generate(
                model,
                tok,
                prompt=ids[hit:],
                max_tokens=limit,
                sampler=sampler,
                prompt_cache=cache,
                prefill_step_size=512,
            ):
                if first is None:
                    first = time.perf_counter() - start
                pieces.append(z.text)
            mx.synchronize()
            end = time.perf_counter() - start
            if first is None:
                raise RuntimeError("Empty model stream")
            results.append(
                dict(
                    role=role,
                    level=i,
                    text="".join(pieces).strip(),
                    tokens=length,
                    prefill=length - hit,
                    kept=hit,
                    offset=before,
                    dropped=dropped,
                    generated=int(z.generation_tokens),
                    peak=float(z.peak_memory),
                    seconds=end,
                    first=first,
                    prepare=prepare,
                )
            )
        del cache
        return results

    warm = "Answer briefly. Which season follows winter?"
    n = len(encode(tok, template, warm))
    print(
        "warm",
        serve(dict(role="warm", users=[warm, warm], lengths=[(n, 0), (n, n - 1)]), 8),
        flush=True,
    )
    for task in tasks:
        work, digest = load_work(task)
        target = BASE / (task + "-outputs.json")
        if target.exists():
            data = json.loads(target.read_bytes())
            assert data["digest"] == digest
        else:
            data = dict(digest=digest, setup=setup, records=[])
        old = data["records"]
        if [r["item"] for r in old] != [r["item"] for r in work[: len(old)]]:
            raise ValueError("Wrong saved answers")
        for i, row in enumerate(work):
            if i < len(old):
                continue
            start = time.perf_counter()
            logs = []
            for slot, t in enumerate(row["turns"]):
                for out in serve(t):
                    logs.append(dict(slot=slot, **out))
            elapsed = time.perf_counter() - start
            old.append(dict(item=row["item"], results=logs, seconds=elapsed))
            print(
                task,
                i + 1,
                len(work),
                len(logs),
                sum(t["prefill"] for t in logs),
                sum(t["generated"] for t in logs),
                round(elapsed, 3),
                flush=True,
            )
            partial = target.with_suffix(".partial")
            partial.write_text(json.dumps(data, ensure_ascii=False))
            partial.replace(target)
            mx.clear_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tasks", nargs="+", choices=["check1", "pilot1", "test1", "test2", "test3"])
    p.add_argument("--audit", action="store_true")
    x = p.parse_args()
    if x.audit:
        for k in x.tasks:
            audit(k)
    elif "check1" in x.tasks:
        raise ValueError("Use --audit for the prior input rehearsal")
    else:
        run(x.tasks)
