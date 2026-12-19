"""Ask for prose only after decoding the actual field. No question labels or answer keys."""

import json

import torch

from src.scale import timeline

from .common import BOOKS, DATA


def main():
    torch.set_num_threads(3)
    records = []
    for b in BOOKS:
        for intervals in [1, 2, 4]:
            passages = timeline(b, intervals)
            evidence = "\n".join(f"[{r['id']}] {r['text']}" for r in passages)
            prompt = (
                "Write a short chronological synopsis of the events supported by the excerpts below. "
                "You only have fragments, so do not fill gaps with outside knowledge. "
                "Select four important events that can be stated independently. "
                "Write exactly FOUR short sentences, one per line. End every line with the number of the passage "
                "that supports that entire sentence in square brackets, like [123]. "
                "Preserve who did what, do not invent causes, and keep the total under 100 words. "
                "Write no title or extra commentary.\n"
                + evidence
                + "\nFour sentences with their passage numbers:"
            )
            records.append(
                dict(
                    book=b,
                    intervals=intervals,
                    ids=[p["id"] for p in passages],
                    prompt=prompt,
                    limit=220,
                )
            )
    (DATA / "narrative_prompts.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
