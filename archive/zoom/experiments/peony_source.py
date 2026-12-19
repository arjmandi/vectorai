"""Group previously generated replies by source coordinates. No reference is loaded."""

from dataclasses import dataclass

import numpy as np

from src.freesia import displays, parts
from src.freesia_book import PRIMARY
from src.guten import WIDTHS, Shelf, check
from src.peony import Graph, enrollment
from src.velocity_store import check_seals

from .common import tokens
from .freesia_read import records, restore
from .guten_data import catalog, inputs
from .magnolia_inputs import tokenizer
from .rooted_data import tab


@dataclass(frozen=True)
class Case:
    graph: Graph
    primary: np.ndarray
    question: str
    reply: tuple
    source: tuple
    identity: tuple
    sizes: tuple

    def answers(self):
        return tuple(tuple(tuple(tokens(a)) for a in v) for v in self.reply)


def inputs_for(qno, q, options, names, bank, shelf, decoded, ids, selected):
    registered = [not names[k].endswith("__independent") for k in ids]
    g = Graph.make(options[ids], registered)
    primary = g.index[selected]
    reply = []
    bits = []
    identity = []
    sizes = []
    for h, dim in enumerate(g.widths):
        v = np.full(dim, -1, "i")
        idx = bank["lookup"][qno, ids, h]
        v[g.index[:, h]] = idx
        check(
            (v >= 0).all()
            and (bank["question"][v] == qno).all()
            and np.array_equal(v[g.index[:, h]], idx)
        )
        reply.append(tuple(decoded[i] for i in v))
        bits.append(tuple(parts(shelf, d, WIDTHS[h]) for d in g.levels[h]))
        identity.append(v)
        sizes.append(np.column_stack([bank["inlen"][v], bank["outlen"][v]]))
    return Case(g, primary, q, tuple(reply), tuple(bits), tuple(identity), tuple(sizes))


def books():
    check_seals(
        "PEONY-CORE",
        "PEONY-SOURCE-CODE",
        "FREESIA-COMBINED",
        "FREESIA-READ-CODE",
        "FREESIA-DEVICE",
        "AZALEA-TEST-DISPLAYS",
        "MAGNOLIA-TEST-DISPLAYS",
        "GUTEN-DATA",
    )
    t = tokenizer()
    for j, (m, r) in enumerate(zip(catalog("test"), tab("freesia_combined_reads"), strict=True)):
        check(r["phase"] == "combined")
        b = inputs(m)
        shelf = Shelf.build(b.chunks)
        data, ref = records(m, r["phase"], j)
        names, runs = displays(data, ref)
        bank = restore(m, r)
        ids = enrollment(names)
        pick = names.index(PRIMARY)
        check(len(ids) == 222 and ref == PRIMARY and pick in ids)
        check(len(names) == 226 and bank["names"].tolist() == list(names))
        selected = int(np.flatnonzero(ids == pick)[0])
        decoded = [
            t.decode(row[:n].tolist(), skip_special_tokens=True)
            for row, n in zip(bank["answers"], bank["outlen"], strict=True)
        ]
        check(len(decoded) == int(r["distinct"]))
        cases = [
            inputs_for(i, q, runs[i], names, bank, shelf, decoded, ids, selected)
            for i, q in enumerate(b.questions)
        ]
        check(len(cases) == 30)
        yield m, tuple(names[k] for k in ids), cases
