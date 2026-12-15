"""Optional Apple Silicon MLX-LM run. Use the isolated generation environment."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
from mlx_lm.sample_utils import make_sampler

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tmp"
FOLDER = ROOT.parent / "bookfield/tmp/qwen"


def check():
    manifest = json.loads((ROOT.parent / "bookfield/data/llm.json").read_text())
    for name, value in manifest["files"].items():
        with (FOLDER / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != value:
                raise ValueError(name)


def requests(task):
    cases = json.loads((CACHE / f"gen_{task}_inputs.json").read_bytes())
    if task == "accounts":
        ids = json.loads((CACHE / "accounts/cohort.json").read_bytes())
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate account in cohort")
        # The account templates use a separate cohort file. These two fields
        # identify outputs only. Neither enters a request or its prompt.
        cases = [dict(row, item=i, kind="accounts") for row, i in zip(cases, ids, strict=True)]
    return cases


def main(tasks):
    check()
    mx.random.seed(719)
    model, tok = load(str(FOLDER))
    template = (FOLDER / "chat_template.jinja").read_text()
    sampler = make_sampler(temp=0.0)

    def code(text):
        return tok.apply_chat_template(
            [dict(role="user", content=text)],
            tokenize=True,
            add_generation_prompt=True,
            chat_template=template,
        )

    def ask(ids, limit, cache):
        mx.synchronize()
        a = time.perf_counter()
        output = []
        for result in stream_generate(
            model,
            tok,
            prompt=ids,
            max_tokens=limit,
            sampler=sampler,
            prompt_cache=cache,
            prefill_step_size=512,
        ):
            if not output:
                prefill = time.perf_counter() - a
            output.append(result.text)
        mx.synchronize()
        return dict(
            text="".join(output).strip(),
            seconds=time.perf_counter() - a,
            first_token_s=prefill,
            input=len(ids),
            generated=int(result.generation_tokens),
            peak_gb=float(result.peak_memory),
        )

    print("warm", ask(code("Reply with OK only."), 6, make_prompt_cache(model)), flush=True)
    for task in tasks:
        cases = requests(task)
        dest = CACHE / f"gen_{task}_outputs.json"
        old = json.loads(dest.read_bytes()) if dest.exists() else []
        if len(old) > len(cases) or any(
            (row["item"], row["kind"]) != (cases[i]["item"], cases[i]["kind"])
            for i, row in enumerate(old)
        ):
            raise ValueError("Cached outputs belong to different inputs")
        for i, row in enumerate(cases):
            if i < len(old):
                continue
            t0 = time.perf_counter()
            inputs = [code(row["prefix"] + q) for q in row["requests"]]
            shared = len(os.path.commonprefix(inputs))
            assert 0 < shared < min(map(len, inputs))
            cache = make_prompt_cache(model)
            answers = []
            for j, (prompt, limit) in enumerate(zip(inputs, row["limits"], strict=True)):
                if j:
                    extra = cache[0].offset - shared
                    assert extra > 0 and trim_prompt_cache(cache, extra) == extra
                    assert all(c.offset == shared for c in cache)
                ans = ask(prompt[shared:] if j else prompt, limit, cache)
                ans["total_tokens"] = len(prompt)
                answers.append(ans)
            elapsed = time.perf_counter() - t0
            del cache
            control = None
            if task == "qa":
                control = ask(inputs[-1], row["limits"][-1], make_prompt_cache(model))
            old.append(
                dict(
                    item=row["item"],
                    kind=row["kind"],
                    shared=shared,
                    seconds=elapsed,
                    answers=answers,
                    cold=control,
                )
            )
            print(
                task,
                i,
                row["kind"],
                shared,
                round(elapsed, 2),
                sum(x["generated"] for x in answers),
                flush=True,
            )
            tmp = dest.with_suffix(".partial")
            tmp.write_text(json.dumps(old, ensure_ascii=False))
            tmp.replace(dest)
            mx.clear_cache()


if __name__ == "__main__":
    main(sys.argv[1:] or ["qa", "summary"])
