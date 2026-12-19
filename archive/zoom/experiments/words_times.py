"""Reconcile grades, reviewer work and full staged cost from issued service records."""

import sys

import numpy as np
import pandas as pd

from src.data import RESULTS

from .common import write
from .reread_times import interval

SCORES = (
    "complete",
    "coverage",
    "four",
    "four_coverage",
    "far",
    "corrected",
    "denominator",
    "words",
    "shown",
)
COSTS = ("warm", "total", "review")


def read(tag):
    return pd.read_csv(RESULTS / (tag + ".csv"))


def forecasts(part):
    a = read(f"conditional_{part}")
    b = read(f"completion_words_{part}")
    table = b[(b.subset == "primary") & (b.cap == 1024)].set_index("method")
    return pd.concat(
        [
            a[a.subset == "primary"].set_index("method")[["complete", "fraction"]],
            table[["full", "fraction"]].rename(columns={"full": "complete"}),
        ]
    )


def analyse(part):
    assert part in ("test", "pilot")
    pilot = part == "pilot"
    tag = f"words_live_{part}"
    front = read(f"words_front_{part}").set_index("book").sort_index()
    cpu = read(f"words_front_{part}_blocks")
    blocks = read(tag + "_blocks")
    books = read(tag + "_books")
    selected = read(tag + "_plan").set_index("role").method
    assert len(set(selected)) == len(selected)
    assert set(books.method) == set(blocks.method) == set(selected)
    assert len(front) == (1 if pilot else 20) and int(front.n.sum()) == (65 if pilot else 1953)
    assert not books.duplicated(["book", "method"]).any()
    assert not blocks.duplicated(["book", "method", "start"]).any()
    assert not blocks.duplicated(["book", "slot", "start"]).any()
    assert not cpu.duplicated(["book", "start"]).any()
    assert (blocks.longest <= 1024).all() and (blocks.longest > 0).all()
    assert (blocks.tokens <= blocks.padded).all() and (blocks.tokens <= blocks.prepared).all()
    assert not ((blocks.quota >= 0) & (blocks.tokens > blocks.quota)).any()
    np.testing.assert_allclose(blocks.seconds, blocks.plan + blocks.verify + blocks.finish)
    np.testing.assert_allclose(front.total, front.build + front.request)
    np.testing.assert_array_equal(cpu.groupby("book").n.sum(), front.n)
    assert ((front.request - cpu.groupby("book").total.sum()) >= -1.0e-6).all()
    panel = {
        k: books[books.method == v].set_index("book").sort_index() for k, v in selected.items()
    }
    y = panel["full"]
    assert np.array_equal(y.reads, 32 * y.n)
    if not pilot:
        assert int(y.eligible.sum()) == 1861 and int(y.four_n.sum()) == 480
        prior = forecasts(part)
    else:
        prior = None
    summaries = []
    differences = []
    for role, book in panel.items():
        name = selected[role]
        assert book.index.equals(front.index)
        np.testing.assert_array_equal(book.n, front.n)
        np.testing.assert_array_equal(
            book[["eligible", "four_n", "distant_n"]], y[["eligible", "four_n", "distant_n"]]
        )
        np.testing.assert_allclose(book.review, book.load + book.seconds)
        np.testing.assert_allclose(book.warm, book.review + front.request)
        np.testing.assert_allclose(book.total, book.warm + front.build)
        calls = blocks[blocks.method == name].merge(
            cpu[["book", "start", "total", "n"]],
            on=["book", "start", "n"],
            validate="one_to_one",
            how="outer",
        )
        assert not calls.isna().any().any()
        fields = ["n", "reads", "tokens", "padded", "prepared", "response", "seconds", "skips"]
        np.testing.assert_allclose(calls.groupby("book")[fields].sum(), book[fields])
        if role in ("quarter", "eighth", "prior", "simple", "sixteenth"):
            limit = {"quarter": 4, "prior": 4, "simple": 4, "eighth": 2, "sixteenth": 1}[role]
            np.testing.assert_array_equal(calls.quota, calls.prepared * limit // 16)
        if role not in ("none", "small"):
            np.testing.assert_array_equal(book.prepared, y.prepared)
        if role == "none":
            assert book.tokens.sum() == 0
        if role == "fixed":
            np.testing.assert_array_equal(book.reads, 8 * book.n)
        if role in ("small", "all", "full"):
            np.testing.assert_array_equal(book.reads, 32 * book.n)
        n = book.n.sum()
        clock = book[["load", "plan", "verify", "finish", *COSTS]].sum()
        summaries.append(
            dict(
                role=role,
                method=name,
                n=n,
                eligible=book.eligible.sum(),
                four_n=book.four_n.sum(),
                books=len(book),
                blocks=len(calls),
                build=front.build.sum(),
                retrieval=front.request.sum(),
                **clock.to_dict(),
                warm_ms=1000 * clock.warm / n,
                p95_seconds=np.quantile(calls.total + calls.load + calls.seconds, 0.95),
                reads=book.reads.sum() / n,
                skipped=book.skips.sum() / n,
                tokens=book.tokens.sum() / n,
                padded=book.padded.sum() / n,
                token_share=book.tokens.sum() / y.tokens.sum(),
                padded_share=book.padded.sum() / y.padded.sum(),
                issued=book.response.sum(),
                max_words=calls.longest.max(),
                **book[list(SCORES)].mean().to_dict(),
                replay=np.nan if pilot else prior.loc[name, "complete"],
                replay_coverage=np.nan if pilot else prior.loc[name, "fraction"],
            )
        )
        groups = np.where(book.index == 37, 35, book.index)
        for ref, other in panel.items():
            if role == ref:
                continue
            for metric in (*SCORES, *COSTS):
                mode = "factor" if metric in COSTS else "difference"
                score, lo, hi = interval(book[metric], other[metric], groups, mode)
                differences.append(
                    dict(role=role, ref=ref, metric=metric, unit=mode, value=score, lo=lo, hi=hi)
                )
    write(tag, summaries)
    write(tag + "_diff", differences)
    print(
        pd.DataFrame(summaries)[
            ["role", "method", "complete", "coverage", "warm", "total", "review", "token_share"]
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    analyse(sys.argv[1])
