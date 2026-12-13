"""Exploratory salience labels selected before a query. Never pass plot labels to the model."""

import json

import numpy as np

from .common import BOOKS, DATA, passages


def main():
    rows = []
    for b in BOOKS:
        source = passages(b)
        for i, chunk in enumerate(np.array_split(np.arange(len(source)), 12)):
            text = "\n".join(f"[{j}] {source[j]['text']}" for j in chunk)
            prompt = (
                "Read this numbered section of a story. Pick the FOUR passages most useful for telling a reader what "
                "happens. Prioritize a specific action, change or consequence over setting, repeated dialogue or description. "
                "Choose passages that make sense on their own and concern different events if possible. "
                "Rank your choices from most important to least. Use only passage numbers from this section. "
                "Return exactly one JSON array of four distinct integer passage numbers. Do not write explanations.\n"
                + text
                + "\nReturn your four passage numbers in order of importance as a JSON array."
            )
            rows.append(
                dict(
                    book=b,
                    chunk=i,
                    start=int(chunk[0]),
                    end=int(chunk[-1]) + 1,
                    prompt=prompt,
                    limit=48,
                )
            )
    (DATA / "salience_prompts.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
