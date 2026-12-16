"""Isolate the remaining answer difference without disclosing generated tokens or logits."""

from dataclasses import replace
from time import perf_counter

import mlx.core as mx
from mlx_lm import load

from src.stable_read import Request, compare, first_change, layers, plan, serve
from src.triangle import exposed

from .generate import FOLDER, check
from .stable_charge import save, tokens, verify
from .triangle_cases import waves
from .triangle_grid import measure
from .turn_generate import encode

SEALS = (
    "STABLE-PLAN",
    "STABLE-CODE",
    "STABLE-LIVE-PLAN",
    "STABLE-CASE-CODE",
    "TRIANGLE-CODE",
    "TRIANGLE-REPLAY-CODE",
)


def device():
    verify(*SEALS)
    check()
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(256 * 1024**2)
    mx.random.seed(7831)
    net, tok = load(str(FOLDER))
    mx.eval(net.parameters())
    if (net.args.head_dim, net.args.num_attention_heads, net.args.num_key_value_heads) != (
        128,
        32,
        8,
    ):
        raise ValueError("Check Qwen3 model")
    return net, tok


def problem(tok):
    archive = {t.role: t for t in waves("test1") if t.row == 45 and t.role in ("progress", "cold")}
    p = archive["progress"]
    seqs = tokens(tok, p)
    template = (FOLDER / "chat_template.jinja").read_text()
    cold = archive["cold"]
    if tuple(tuple(encode(tok, template, text)) for text in cold.texts) != seqs:
        raise ValueError("Different input token sequences")
    if p.sizes[:3] != ((471, 0), (823, 428), (1542, 780)) or any(e.affected for e in p.events[:3]):
        raise ArithmeticError("Wrong residual case")
    return archive, seqs


def designs(seqs):
    """Use all four prompts to plan. Compare the third one only."""
    cold = plan(seqs, "existing", True)
    prior = plan(seqs, "existing", False)
    yield "cold", cold, "cold", True, False
    yield "cached", prior, "progress", True, False
    yield "cold_skip", cold, "cold", False, False
    yield "cached_skip", prior, "progress", False, False
    yield "cached_copy", prior, "progress", False, True
    yield "cached_mask", tuple(replace(p, rule="explicit") for p in prior), "cached", False, False
    sizes = tuple(p.keep for p in prior[1:3])
    ends = (*sizes, *prior[2].ends)
    for rule in ("auto", "explicit"):
        request = Request(0, ends, rule)
        yield "boundaries_" + rule, (request,), "cached", False, False
    for policy in ("uniform", "planned", "flexible"):
        baseline = policy + "_cold"
        warm = plan(seqs, policy, False)
        yield baseline, plan(seqs, policy, True), "cold", False, False
        yield policy, warm, baseline, False, False
        if policy == "uniform":
            yield "uniform_copy", warm, baseline, False, True


def verify_shapes(specs):
    pairs = set()
    for _, paths, _, _, _ in specs:
        for req in paths[:3]:
            start = req.keep
            for end in req.ends:
                pairs.add((start, end - start))
                start = end
    result = []
    for n, t in sorted(pairs):
        hits, leak, fixed, after = measure(n, t, 128, 32, mx.bfloat16, "gpu")
        result.append(
            dict(
                prior=n,
                active=t,
                expected=exposed(n, t),
                seen=hits,
                leak=leak,
                fixed=fixed,
                after=after,
            )
        )
    return result


def compare_case(net, tok, archive, seqs):
    designs_all = list(designs(seqs))
    shapes = verify_shapes(designs_all)
    save("case_shapes", shapes)
    samples = {}
    rows = []
    depth = []
    first = perf_counter()
    for tag, paths, reference, generate, copy in designs_all:
        cache = None
        indices = range(3) if len(paths) > 1 else [2]
        for j, i in enumerate(indices):
            request = paths[j]
            cache, out = serve(
                net,
                tok,
                cache,
                seqs[i],
                request,
                copy=copy,
                generate=generate or i == 2,
                detail=i == 2,
                capture=i == 2,
            )
            if tag in ("cold", "cached"):
                old = archive[reference].answers[i]
                if old["text"] != out.text or old["generated"] != len(out.ids):
                    raise ArithmeticError("Archived answer did not reproduce")
        del cache
        if tag in ("cold", "cached", "uniform_cold", "planned_cold", "flexible_cold"):
            samples[tag] = out
        key = {"progress": "cached"}.get(reference, reference)
        if tag == "cached":
            key = "cold"
        target = samples[key]
        diff = compare(target, out)
        stats = first_change(target, out)
        rows.append(
            dict(
                mode=tag,
                base=key,
                keep=request.keep,
                blocks=len(request.ends),
                generated=len(out.ids),
                **diff,
                **stats,
            )
        )
        for i, (dk, dv) in enumerate(layers(target.kv, out.kv)):
            depth.append(dict(mode=tag, base=key, layer=i, key=dk, value=dv, n=out.kv[i][0].size))
        print(
            tag,
            key,
            diff["discrepancy"],
            stats["common"],
            round(perf_counter() - first, 3),
            flush=True,
        )
    save("case", rows)
    save("case_layers", depth)


def main():
    net, tok = device()
    archive, seqs = problem(tok)
    compare_case(net, tok, archive, seqs)


if __name__ == "__main__":
    main()
