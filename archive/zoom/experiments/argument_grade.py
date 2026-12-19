"""Open the test judgments only after all ArguAna retrieval traces are sealed."""

import csv
import json

import numpy as np

from src.argument_data import HOME, N_QUERY, N_DOC, texts, read, save
from src.argument_grade import addresses, grade, describe, paired
from src.argument_score import METHODS, check
from src.data import ROOT
from src.edge_data import digest
from src.vertex_study import verify

from .argument_fetch import fetch
from .argument_read import file, SEALS


def inputs():
    docid, docs, _ = texts("document")
    queryid, questions, _ = texts("query")
    with (HOME / "keys/test.tsv").open() as f:
        labels = list(csv.DictReader(f, delimiter="\t"))
    target = {r["query-id"]: r["corpus-id"] for r in labels}
    if len(target) != len(labels) or not all(int(r["score"]) == 1 for r in labels):
        raise ValueError("Check judgments")
    remove, gold, group, alias = addresses(docid, docs, queryid, questions, target)
    if (len(queryid), len(set(questions)), int(alias.sum()), int((gold < 0).sum())) != (
        1406,
        1298,
        108,
        5,
    ):
        raise ValueError("Changed benchmark")
    return remove, gold, group, alias


def main():
    for k in (*SEALS, "ARGUMENT-ORDERS", "ARGUMENT-GRADE"):
        verify(k + ".sha256")
    fetch()
    signatures = {k: digest(ROOT / (k + ".sha256")) for k in SEALS}
    work = read("work")
    if tuple(r["method"] for r in work) != METHODS:
        raise ValueError("Wrong method inventory")
    ranks = {}
    for r in work:
        source = file(r["method"])
        if digest(source) != r["sha256"]:
            raise ValueError("Input file altered")
        with np.load(source, allow_pickle=False) as t:
            if len(t["ids"]) != N_QUERY or json.loads(str(t["seal"]))["inputs"] != signatures:
                raise ValueError("Replaced reader")
            check(t["ids"], t["cost"], N_DOC)
            ranks[r["method"]] = t["ids"]
    remove, gold, groups, alias = inputs()
    panel = grade(ranks, remove, gold)
    save("outcomes", describe(panel, gold, groups, alias))
    save("pairs", paired(panel, groups))
    print("verified", len(gold), len(np.unique(groups)), len(panel), flush=True)


if __name__ == "__main__":
    main()
