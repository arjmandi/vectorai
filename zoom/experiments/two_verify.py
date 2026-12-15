"""Live and offline agreement tests using only the training diagnostics."""

import sys
from itertools import batched

import numpy as np

from src.two_linear import design
from src.two_reader import charge, finish, infer
from src.two_refine import OBSERVED, refine, round16
from src.two_sentences import conditional, replies
from src.two_titles import Network

from .two_bids import index, prepare, sample
from .two_load import load
from .two_titles import tasks


def verify(release, n=512):
    reader, _ = load(release, complete=True)
    total = checks = 0
    for block in batched(tasks("probe", n, release), 64):
        batch = [q for q, _ in block]
        panels = reader.propose(batch, "quick")
        reader.screen(panels)
        full = [p.run("full", 1) for p in panels]
        data, f, odds, other = reader.review(panels, full, record=True)
        slow = reader.review(panels, full)
        cursor = 0
        for p, line in zip(panels, slow, strict=True):
            end = cursor + len(p.ids)
            x, addr = conditional(Network(p.row), p.ids)
            expected = round16(x)
            joined = np.vstack(f[cursor:end])
            np.testing.assert_array_equal(expected, joined)
            raw = np.concatenate(odds[cursor:end])
            raw_second = refine(p.net, p.ids, expected, raw, reader.memory)
            term = reader.linear.coordinates(p.row.question, p.titles, p.lines)
            back = np.column_stack((raw_second[:, :-OBSERVED], term, raw_second[:, -OBSERVED:]))
            np.testing.assert_array_equal(back, np.vstack(other[cursor:end]))
            for i, a in enumerate(p.fast):
                if a.logits:
                    s, e = sum(len(v) for v in p.lines[:i]), sum(len(v) for v in p.lines[: i + 1])
                    np.testing.assert_array_equal(term[s:e], design(a.logits))
            raw_answer = infer(reader.learned["combo"], [back])[0]
            assert finish(p, line) == replies(addr, raw_answer, 1)
            cursor = end
        assert cursor == len(data)
        tables = [sample(p, z, key) for p, z, (_, key) in zip(panels, slow, block, strict=True)]
        ctx = prepare({k: np.array([s[k] for s in tables]) for k in tables[0]})
        for method, fee in [
            ("joint", 0.0003),
            ("joint", 0.01),
            ("whole", 0.001),
            ("gain", 0.003),
            ("risk", 0.005),
            ("full", 0),
            ("long", 0),
            ("unresolved", 0),
            ("margin", 1.5),
            ("all_low", 2),
            ("none", 0),
        ]:
            picks = [p.run(method, fee) for p in panels]
            want = index(ctx, method, fee)
            for i, (p, ids) in enumerate(zip(panels, picks, strict=True)):
                code = sum(1 << j for j in ids)
                assert code == want[i], (release, i, method, code, want[i])
                assert charge(p, ids)["charges"] == ctx["units"][i, code]
            if total < 128:
                live = reader.serve(batch, "quick", method, fee)
                for p, ids, z, (reply, receipt) in zip(panels, picks, slow, live, strict=True):
                    assert reply == finish(p, {j: z[j] for j in ids})
                    assert receipt["reviewed"] == sum(len(p.lines[j]) for j in ids)
            checks += len(panels)
        total += len(panels)
    print(release, total, checks, "OK", flush=True)


if __name__ == "__main__":
    for version in sys.argv[1:]:
        verify(version)
