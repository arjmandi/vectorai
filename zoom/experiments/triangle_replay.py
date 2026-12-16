"""Replay paired greedy continuations from a shared trimmed prompt. Keep all text private."""

import argparse
import hashlib
import json
import os
from collections import defaultdict
from dataclasses import asdict
from time import perf_counter

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler

from src.prefix_order import prefix
from src.triangle import STEP
from src.triangle_branch import branch, confirm, rule, trim

from .generate import FOLDER, check
from .triangle_cases import CACHE, EARLY, ROOT, all_cases, read, write
from .turn_generate import encode

DEST = CACHE / "triangle"


def seal():
    for key in ("CODE", "COUNTS", "PLAN", "REPLAY-PLAN", "REPLAY-CODE", "GRID-GPU", "GRID-CPU"):
        for line in (ROOT / f"TRIANGLE-{key}.sha256").read_text().splitlines():
            digest, name = line.split("  ", 1)
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise ArithmeticError("Changed file " + name)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify_prompts(c, prompts):
    if len(prompts) != len(c.sizes):
        raise ValueError("Wrong number of questions")
    shared = len(os.path.commonprefix(prompts)) if c.study in EARLY else None
    prev = []
    for i, (p, (n, m)) in enumerate(zip(prompts, c.sizes, strict=True)):
        expected = (
            0
            if not i or c.role == "cold"
            else shared
            if shared is not None
            else min(len(p) - 1, prefix(prev, p))
        )
        if expected != m or len(p) != n or p[:m] != prev[:m]:
            raise ArithmeticError("Changed prompt or prefix")
        prev = p


def draw(net, tok, cache, full, event, limit, correct):
    trim(cache, event.kept)
    mx.synchronize()
    start = perf_counter()
    parts = []
    generated = None
    with rule(net, correct) as observations:
        for response in stream_generate(
            net,
            tok,
            prompt=full[event.kept :],
            max_tokens=limit,
            sampler=make_sampler(temp=0.0),
            prompt_cache=cache,
            prefill_step_size=STEP,
        ):
            parts.append(response.text)
            generated = int(response.generation_tokens)
    mx.synchronize()
    seconds = perf_counter() - start
    if generated is None or not 1 <= generated <= limit:
        raise ArithmeticError("Empty result")
    confirm(observations, event)
    return dict(
        text="".join(parts).strip(),
        generated=generated,
        seconds=seconds,
        inputs=sum(t for _, t, _ in observations),
        exposure=sum(r for _, _, r in observations),
    )


def paired(net, tok, c, prompts):
    events = c.events
    indices = [i for i, e in enumerate(events) if e.affected]
    first, last = min(indices), max(indices)
    cache = make_prompt_cache(net)
    steps = []
    for i in range(first):
        out = draw(net, tok, cache, prompts[i], events[i], c.limits[i], False)
        steps.append(dict(legacy=out, revised=out))
    trim(cache, events[first].kept)
    left, right = branch(net, cache), branch(net, cache)
    del cache
    for i in range(first, last + 1):
        a = draw(net, tok, left, prompts[i], events[i], c.limits[i], False)
        b = draw(net, tok, right, prompts[i], events[i], c.limits[i], True)
        steps.append(dict(legacy=a, revised=b))
    return steps


def validate(c, report):
    if report["data"] != fingerprint(asdict(c)) or report["name"] != c.name:
        raise ArithmeticError("Changed saved chain")
    n = max(i for i, v in enumerate(c.events) if v.affected) + 1
    if len(report["steps"]) != n or report["checksum"] != fingerprint(report["steps"]):
        raise ArithmeticError("Partial results")
    for j, (step, event) in enumerate(zip(report["steps"], c.events[:n], strict=True)):
        for mode in ("legacy", "revised"):
            a = step[mode]
            if (
                not isinstance(a["text"], str)
                or not 1 <= a["generated"] <= c.limits[j]
                or not a["seconds"] > 0
                or a["inputs"] < event.prompt
                or a["exposure"] != event.local
            ):
                raise ValueError("Bad sample")


def save(path, report):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def targets():
    cohort = [c for c in all_cases() if any(o.affected for o in c.events)]
    if len(cohort) != 151 or sum(o.affected for c in cohort for o in c.events) != 253:
        raise ArithmeticError("Unfamiliar menu")
    return cohort


def compare(c, record):
    validate(c, record)
    out = []
    for j, step in enumerate(record["steps"]):
        a, b, v = step["legacy"], step["revised"], c.answers[j]
        out.append(
            dict(
                affected=c.events[j].affected,
                archive=int(a["text"] != v["text"]),
                archive_tokens=int(a["generated"] != v["generated"]),
                changed=int(a["text"] != b["text"]),
                tokens=int(a["generated"] != b["generated"]),
                net=int(b["text"] != v["text"]),
                emitted_old=a["generated"],
                emitted_new=b["generated"],
                control_s=a["seconds"],
                revised_s=b["seconds"],
            )
        )
    return out


def summarize(phase, cases):
    groups = defaultdict(list)
    for c in cases:
        for row in compare(c, read(DEST / (c.name + ".json"))):
            groups[c.study, int(row.pop("affected"))].append(row)
    report = []
    for (study, affected), rows in sorted(groups.items()):
        report.append(
            dict(
                study=study,
                affected=affected,
                n=len(rows),
                **{k: sum(r[k] for r in rows) for k in rows[0]},
            )
        )
    write("replay_" + phase, report)
    for r in report:
        print(r, flush=True)


def run(phase):
    seal()
    check()
    cases = targets()
    if phase == "pilot":
        seen = set()
        subset = []
        for c in cases:
            if c.study not in seen:
                subset.append(c)
                seen.add(c.study)
        cases = subset
    DEST.mkdir(exist_ok=True, parents=True)
    mx.random.seed(7831)
    net, tok = load(str(FOLDER))
    if net.args.head_dim != 128 or net.args.num_attention_heads != 32:
        raise ArithmeticError("Unexpected attention layout")
    template = (FOLDER / "chat_template.jinja").read_text()
    start = perf_counter()
    for i, c in enumerate(cases, 1):
        p = DEST / (c.name + ".json")
        prompts = [encode(tok, template, text) for text in c.texts]
        verify_prompts(c, prompts)
        if not p.exists():
            steps = paired(net, tok, c, prompts)
            report = dict(
                name=c.name,
                data=fingerprint(asdict(c)),
                prompts=fingerprint(prompts),
                steps=steps,
                checksum=fingerprint(steps),
            )
            validate(c, report)
            save(p, report)
        report = read(p)
        if report["prompts"] != fingerprint(prompts):
            raise ArithmeticError("Changed tokenization")
        comp = compare(c, report)
        print(
            i,
            len(cases),
            c.study,
            len(comp),
            sum(v["archive"] for v in comp),
            sum(v["changed"] for v in comp),
            round(perf_counter() - start, 2),
            flush=True,
        )
    summarize(phase, cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("pilot", "all"))
    run(parser.parse_args().phase)
