"""Model prompts contain only public sources and requests. Held-out labels remain separate."""

import numpy as np
import orjson
from tokenizers import Tokenizer

from src.data import CACHE, RESULTS, ROOT, key, squad
from src.overview import render

from .common import write
from .scidata import load


def qa_inputs(tokenizer):
    d = squad("test")
    lengths = np.array(
        [len(z.ids) for z in tokenizer.encode_batch(d.docs, add_special_tokens=False)]
    )
    rows = []
    items = []
    meta = []
    for group, title in enumerate(dict.fromkeys(d.title)):
        docs = np.flatnonzero(np.asarray(d.title) == title)
        if lengths[docs].sum() > 6000:
            continue
        qs = sorted(
            np.flatnonzero(d.cluster == group).tolist(), key=lambda i: key("gen:" + d.ids[i])
        )
        seen = set()
        selected = []
        for i in qs:
            if d.queries[i] not in seen:
                selected.append(i)
                seen.add(d.queries[i])
            if len(selected) == 12:
                break
        assert len(selected) == 12
        content = "\n\n".join(f"[{j + 1}] {d.docs[p]}" for j, p in enumerate(docs))
        prefix = (
            "Read the numbered passages below. Answer a question using only the passages. "
            "Give the passage number in square brackets followed by the shortest exact quote that answers the question. "
            "Use one line. For example, [3] the green door. Do not add an explanation.\n\n"
            + content
            + "\n\n"
        )
        rows.append(dict(group=group, docs=docs.tolist(), selected=selected))
        items.append(
            dict(
                task="qa",
                kind="source",
                item=group,
                prefix=prefix,
                requests=["Question: " + d.queries[i] for i in selected],
                limits=[64] * 12,
            )
        )
        meta.append(
            dict(
                article=group,
                passages=len(docs),
                questions=12,
                source_tokens=lengths[docs].sum(),
                question_ids=" ".join(d.ids[i] for i in selected),
            )
        )
        if len(items) == 12:
            break
    write("generation_qa_cases", meta)
    (CACHE / "gen_qa_map.json").write_bytes(orjson.dumps(rows))
    return items


def overview(tokenizer):
    paths = orjson.loads((RESULTS / "joint_reserve_paths.json").read_bytes())
    choices = [r["path"] for r in paths if r["method"] == "joint"]
    records = []
    meta = []
    instructions = [
        "Give the main contribution in one concise sentence of at most 48 words.",
        "Summarize the main contributions of the paper in at most 112 words.",
        "Write a self-contained research abstract including motivation, approach and results in at most 224 words.",
    ]
    for i, r in enumerate(load("reserve")[:24]):
        source = " ".join(r["sentences"])
        ids = tokenizer.encode(source, add_special_tokens=False).ids
        short = render(r["sentences"], choices[i])[-1]
        if len(ids) > 6144:
            source = (
                tokenizer.decode(ids[:4608])
                + "\n[... omitted ...]\n"
                + tokenizer.decode(ids[-1536:])
            )
        meta.append(
            dict(
                index=i,
                id=r["id"],
                provenance=r["source"],
                body_tokens=len(ids),
                truncated=int(len(ids) > 6144),
            )
        )
        for kind, s in [("body", source), ("extract", short)]:
            prefix = (
                "Use only the supplied material. Preserve qualifications, scientific names and numbers. Return the requested summary alone, without headings or commentary.\n\nTitle: "
                + r["title"]
                + "\n\nText: "
                + s
                + "\n\n"
            )
            records.append(
                dict(
                    task="summary",
                    kind=kind,
                    item=i,
                    prefix=prefix,
                    requests=instructions,
                    limits=[110, 250, 475],
                )
            )
    write("generation_summary_cases", meta)
    return records


def main():
    t = Tokenizer.from_file(str(ROOT.parent / "bookfield/tmp/qwen/tokenizer.json"))
    t.no_padding()
    t.no_truncation()
    for task, items in [("qa", qa_inputs(t)), ("summary", overview(t))]:
        (CACHE / f"gen_{task}_inputs.json").write_bytes(orjson.dumps(items))
        print(task, len(items), sum(len(x["requests"]) for x in items))


if __name__ == "__main__":
    main()
