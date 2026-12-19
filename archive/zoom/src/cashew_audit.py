"""Independent accounting after the serving clock stops. No answers or labels here."""

import numpy as np

from .amaranth import Dispatch, Reply
from .guten import check
from .mango_replay import quoted
from .pansy import PRODUCT


def serial(result):
    """Expose the actual bid of just one question. Release only previously paid receipts."""
    candidate = result.queue
    known = result.purchases.open
    other = Dispatch(result.request.reader, result.proposal.price)
    n = len(known)
    path = []
    for _ in range(result.metrics["budget"]):
        q = int(np.argmax(other.offers))
        if other.offers[q] <= 0:
            break
        i = np.array([q])
        j = other.next[i]
        check(known[i, j].all(), "Serial queue asked for a reply absent from the certificate")
        path.append((q, int(j[0])))
        other.receive(
            i, j, Reply(candidate.raw[i, j], candidate.peak[i, j], candidate.nonempty[i, j])
        )
    check(len(path) == known.sum() and len(set(path)) == len(path))
    for k in (
        "order",
        "depth",
        "next",
        "credit",
        "raw",
        "peak",
        "nonempty",
        "posterior",
        "price",
        "score",
        "offers",
    ):
        check(np.array_equal(getattr(candidate, k), getattr(other, k), equal_nan=True), k)
    decision = other.deliver(result.proposal.overlap, result.proposal.nonempty)
    check(np.array_equal(decision, result.chosen))
    check(other.depth.shape == (n,))
    return len(path)


def inspect(z, documents, questions, tokenize, budget):
    """Reconstruct addresses, text and total work solely from a closed trace."""
    n = len(questions)
    check(n == len(z["tags"]) and len(set(questions)) == n)
    ids = z["ids"]
    check(ids.shape == (n, 8) and ids.min() >= 0 and ids.max() < len(documents))
    check((np.diff(np.sort(ids, axis=1), axis=1) > 0).all())
    lead = z["p"].argmax(1)
    check(np.array_equal(z["leader"], lead))
    check(np.array_equal(z["endpoints"].shape, (n, 2)))
    paid = z["credit"] > 0
    check((z["credit"] >= 0).all() and (z["cost"] > 0).all() and (z["cost"] <= 384).all())
    check((z["raw"][~paid] == 0).all() and not z["paid_nonempty"][~paid].any())
    check(np.array_equal(z["raw"][:, :, 6], paid * z["cost"]))
    for key in ("posterior", "peak"):
        check((z[key][~paid] == 0).all() and (z[key] >= 0).all() and (z[key] <= 1).all())
    reach = np.zeros((n, 8), bool)
    depth = np.zeros(n, int)
    start = 0
    for m in z["sizes"]:
        i, j = (z[k][start : start + m] for k in ("asked", "ranked"))
        check(m > 0 and len(i) == len(np.unique(i)) == len(j) == m)
        check(
            (i >= 0).all()
            and (i < n).all()
            and (j >= 0).all()
            and (j < 8).all()
            and not reach[i, j].any()
        )
        check(np.array_equal(z["order"][i, depth[i]], j))
        reach[i, j] = True
        depth[i] += 1
        start += m
    check(start == len(z["asked"]) == len(z["ranked"]) == int(paid.sum()) <= budget)
    check(np.array_equal(depth, z["depth"]) and np.array_equal(reach, paid))
    check((z["order"][np.arange(8) >= depth[:, None]] == -1).all())
    check(np.array_equal(z["price"] > 0, np.arange(8) < depth[:, None]))
    check((z["choices"][:, PRODUCT, 1] > z["choices"][:, PRODUCT, 0]).all())
    for i, j in zip(*np.nonzero(paid), strict=True):
        page = documents[ids[i, j]]
        a, b = z["raw"][i, j, :2].astype(int)
        check(0 <= a < b <= len(page) and page[a:b].strip() == page[a:b])
        check(bool(tokenize(page[a:b])) == z["paid_nonempty"][i, j])
    for i, (tag, c) in enumerate(zip(z["tags"], z["chosen"], strict=True)):
        check(0 <= c <= 8)
        doc = ids[i, lead[i]]
        a, b = map(int, z["endpoints"][i])
        check(0 <= a < b <= len(documents[doc]))
        check(bool(tokenize(documents[doc][a:b])) == z["nonempty"][i])
        j = c if c < 8 else lead[i]
        check(bool(paid[i, j]) == (c < 8))
        if c < 8:
            doc = ids[i, c]
            a, b = map(int, z["raw"][i, c, :2])
        lo, hi = quoted(documents, doc, a, b)
        check(np.array_equal(tag, [doc, lo, hi, depth[i], z["cost"][i, paid[i]].sum(), j]))
    return dict(
        n=n,
        reads=start,
        depth_max=int(depth.max()),
        rounds=len(z["sizes"]),
        paid_pieces=int(z["tags"][:, 4].sum()),
        untouched=int((depth == 0).sum()),
        multiple=int((depth > 1).sum()),
        fallback=int(((z["chosen"] == 8) & (depth > 0)).sum()),
    )


def crosscheck(result, index):
    """Two independent full-reader paths, plus a literal enumeration of all allowed spans."""
    from .mint import direct
    from .squadshifts_device import read
    from .yew import Work
    from .yew_reader import evaluate

    request = result.request
    q = result.queue
    err = 0.0
    count = different = changed = 0
    for i, j in result.purchases.waves:
        w = Work.make(request.linear, request.ids, i, j)
        standard = read(
            index.model,
            index.docs,
            index.pages,
            [request.state.search.text[a] for a in i],
            w.page,
            j,
        )
        paid = evaluate(
            w,
            (index.model, None),
            None,
            index.docs.spans,
            index.pages,
            "original",
            1.0,
            archive=True,
        )
        for actual in (standard, paid.raw):
            different += int((actual != q.raw[i, j]).any(1).sum())
            changed += int((actual[:, :2] != q.raw[i, j, :2]).any(1).sum())
        ptr = np.r_[0, np.cumsum(w.d + 1)]
        rows = paid.points()
        check(len(rows) == ptr[-1])
        peak = np.array(
            [direct(rows[a:b], g)[1] for a, b, g in zip(ptr[:-1], ptr[1:], paid.guess, strict=True)]
        )
        err = max(err, float(np.max(np.abs(peak - q.peak[i, j]))))
        count += len(i)
    return dict(
        checked=count, compared=2 * count, changed=changed, different=different, max_peak_error=err
    )
