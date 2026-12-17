"""Collect every non-Gutenberg QuALITY request. Never select by answer or difficulty."""

from tokenizers import Tokenizer

from src.folio_data import FOLDER, LETTERS, data, digest
from src.vantage_data import SIZES, group, produce, require, write


def main():
    tokenizer = Tokenizer.from_file(str(FOLDER / "tokenizer.json"))

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    require([encode(c) for c in LETTERS] == [[i] for i in range(32, 36)])
    ids, texts, people = {}, {}, set()
    panel = []
    for split, expected in SIZES.items():
        records = data(split)
        for x in records:
            owner = split, x["source"], x["article_id"]
            require(ids.setdefault(x["article_id"], owner) == owner)
            identity = digest(x["article"].strip().encode())
            require(texts.setdefault(identity, owner) == owner)
            for q in x["questions"]:
                key = q["question_unique_id"]
                require(key not in people)
                people.add(key)
        group_rows = [produce(split, j, entry, encode) for j, entry in enumerate(group(records))]
        counts = len(group_rows), sum(v["n"] for v in group_rows)
        require(counts == expected)
        print(
            split, counts, sum(v["prefix"] for v in group_rows), sum(v["ask"] for v in group_rows)
        )
        panel += group_rows
    write("inputs", panel)


if __name__ == "__main__":
    main()
