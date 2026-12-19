"""Generate a self-contained study companion with precomputed readings and field samples."""

import json

import numpy as np
import torch

from experiments.common import BOOKS, DATA, OUT, RESULTS, ROOT, TMP, labels, metrics, read, supports
from experiments.judge_fields import parse
from src.attention_flow import probability
from src.field import WEIGHTS, analytic, basis, exact_root, generate, load, solve_grid
from src.memory import get_level

SIZES = [2, 3, 5, 9, 17, 33, 65, 129, 257, 513, 4097, 65537]


def array(x):
    return np.round(x.astype(float), 7).tolist()


def get(path):
    return json.loads(path.read_text())


def solve(coeff, r):
    n = max(1, 4_194_304 // r)
    flat = coeff.reshape(-1, 9)
    mat = basis(r)
    return np.concatenate(
        [solve_grid(flat[i : i + n] @ mat) for i in range(0, len(flat), n)]
    ).reshape(coeff.shape[:-1])


def book_data(b, op):
    out = {}
    original = get(TMP / f"{b}-lexical-rows.json")
    estimated = get(TMP / f"{b}-latent-rows.json")
    out["passages"] = [
        dict(exact=a["text"], latent=d["text"], ch=a["chapter"], n=a["tokens"])
        for a, d in zip(original, estimated, strict=True)
    ]
    out["bands"] = {
        "language": np.load(OUT / f"{b}-bands.npy").tolist(),
        **{
            method: np.load(RESULTS / f"{b}-{method}.npy").tolist()
            for method in ("midpoint", "centrality")
        },
    }
    out["audit"] = {
        "summary": [a for a in read("all_results") if a["book"] == b],
        "byHead": [a for a in read("all_heads") if a["book"] == b],
        "byGrid": [a for a in read("all_grids") if a["book"] == b and a["model"] == "ddim"],
    }
    out["events"] = labels(b, "events")
    out["narration"] = get(RESULTS / "narrative.json")[b]
    out["edited"] = get(DATA / "edited.json")[b]
    questions = labels(b)
    expected = supports(b)
    out["qa"] = questions
    for i, r in enumerate(out["qa"], 1):
        r["support"] = sorted(expected[i - 1])
        r["readers"] = {
            x["reader"]: x["generated"]
            for x in read("qa_reviewed")
            if x["book"] == b and int(x["id"]) == i
        }
    score, params = get_level(b).params(np.load(OUT / f"{b}-queries.npy"))
    coeff = generate(op, params)
    ref = exact_root(params)
    reference = probability(10 * score, mode="softmax")
    out["runs"] = {}

    def add(key, r, z, err, kind):
        order = np.argsort(-z, axis=1, kind="stable")
        out["runs"][f"{key}{r}"] = dict(
            three=order[:, :3].tolist(),
            hits=metrics(order, expected)["hit3"],
            unit=kind,
            errors=err,
        )
        if key == "learned" and r == 33:
            assert out["runs"][key + str(r)]["three"] == [
                a["top"] for a in get(RESULTS / "questions.json")[b]
            ]

    for r in SIZES:
        z = solve(coeff, r)
        add("learned", r, z, array(abs(z - ref).mean(1)), "mean state error")
        if r <= 513:
            att = probability(10 * score, r)
            add("flow", r, att, array(abs(att - reference).sum(1) * 0.5), "total variation")
    add("exact", 0, ref, [0] * 36, "reference state")
    add("weighted", 0, params @ WEIGHTS, [None] * 36, "direct score")
    add("cosine", 0, score, [None] * 36, "direct score")
    return out


def field_data(op):
    prompts = get(DATA / "field_prompts.json")
    answers = get(RESULTS / "field_llm.json")
    data = []
    for p, sample in zip(prompts, answers, strict=True):
        n = p["nodes"]
        value = parse(sample["answer"], n)
        assert value is not None
        b = np.array([p["bias"]], dtype="f")
        ref = analytic(b, np.linspace(-1, 1, n, dtype="f"))
        learned = (generate(op, b) @ basis(n))[0]
        truth = exact_root(b)[0]
        stats = {
            k: dict(mae=float(np.mean(abs(g - ref))), root=float(solve_grid(g)), grid=array(g))
            for k, g in [("exact", ref), ("language", value), ("learned", learned)]
        }
        data.append(dict(**p, root=float(truth), values=stats))
    return data


def main():
    torch.set_num_threads(4)
    model = load()
    data = {b: book_data(b, model) for b in BOOKS}
    data["fields"] = field_data(model)
    data["sizes"] = SIZES
    samples = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "</", "<\\/"
    )
    template = (ROOT / "publications" / "lab.html").read_text()
    page = template.replace("/*DATA*/", samples)
    (OUT / "Book-field-lab.html").write_text(page)
    print(len(page), "characters", flush=True)


if __name__ == "__main__":
    main()
