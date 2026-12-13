"""Questions for an independent language reader of the actual, isolated decoder outputs."""

import json

from .common import BOOKS, DATA, TMP, labels, read


def main():
    ranks = {
        (r["book"], int(r["question"]), r["method"]): [int(i) for i in r["top3"].split()]
        for r in read("ranks")
    }
    rows = []
    for b in BOOKS:
        values = {
            v: json.loads((TMP / f"{b}-{v}-rows.json").read_text()) for v in ["lexical", "latent"]
        }
        title = {"alice": "Alice's Adventures in Wonderland", "oz": "The Wonderful Wizard of Oz"}[b]
        for i, row in enumerate(labels(b), start=1):
            question = row["question"]
            for method, channel in [
                ("closed", "none"),
                ("diffusion", "latent"),
                ("diffusion", "lexical"),
                ("weighted", "lexical"),
                ("hidden", "lexical"),
                ("reference", "lexical"),
            ]:
                if method == "closed":
                    passages = []
                    instruction = "Use your existing knowledge. If unsure, reply UNKNOWN."
                else:
                    passages = (
                        [int(a) for a in row["ids"].split(",")]
                        if method == "reference"
                        else ranks[b, i, method]
                    )
                    evidence = "\n".join(
                        f"[{j + 1}] " + values[channel][idx]["text"]
                        for j, idx in enumerate(passages)
                    )
                    instruction = (
                        "Use only the supplied excerpts. If they do not contain the answer, reply UNKNOWN. Avoid guessing.\n"
                        + evidence
                    )
                prompt = f"The book is {title}. Answer the question with only a short phrase of at most 12 words. Do not give citations or commentary. {instruction}\nQuestion: {question}\nAnswer:"
                rows.append(
                    dict(
                        book=b,
                        question=i,
                        method=method,
                        channel=channel,
                        anchors=passages,
                        prompt=prompt,
                        limit=28,
                    )
                )
    (DATA / "qa_prompts.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
