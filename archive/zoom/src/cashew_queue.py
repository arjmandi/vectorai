"""Fresh budgets and an intervention on the first bids only."""

import numpy as np

from .cashew import HOME
from .guten import check
from .papaya_order import SEED
from .pecan import BILLS, MAIN
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals

ORDER = (MAIN, *(t for t in BILLS if t != MAIN))
CASES = tuple((b, s) for b in ORDER for s in (0, 1))


def code(b, s):
    check((b, s) in CASES)
    return f"{b}_{s}"


def path(b, s):
    return HOME / ("check_" + code(b, s) + ".npz")


def name(b, s):
    return "cashew_check_" + code(b, s)


def reopen(b, s):
    check_seals("CASHEW-CHECK-" + code(b, s).replace("_", "-"))
    (row,) = table(name(b, s) + "_audit")
    check(digest(path(b, s)) == row["sha"])
    with np.load(path(b, s)) as archive:
        return dict(archive)


def permutation(n, shuffle):
    check(n > 0 and shuffle in (0, 1))
    return np.random.default_rng(SEED).permutation(n) if shuffle else np.arange(n)


def service(record, assets, questions, tokenize, budget, shuffle):
    from .amaranth import PRIMARY, Dispatch
    from .cashew_read import Purchase, predict
    from .cashew_run import Delivery, deliver, serve
    from .queue_live import now

    check((budget, shuffle) in CASES)
    if not shuffle:
        return serve(record, assets, questions, tokenize, budget)
    start = now()
    request = record.prepare(questions, assets)
    prepared = now()
    p = predict(request, record, assets, tokenize)
    p.price = p.price[permutation(len(questions), 1)]
    offered = now()
    purchase = Purchase(record, request, tokenize)
    queue = Dispatch(request.reader, p.price, PRIMARY).run(purchase, budget)
    decided = now()
    replies, tags, choices = deliver(record, request, p, queue)
    check(np.array_equal(purchase.open, queue.credit > 0))
    check(purchase.calls == int(queue.depth.sum()) == budget)
    check(purchase.active == int(tags[:, 4].sum()))
    check(len(replies) == len(questions) == len(tags) == len(p.leader))
    done = now()
    metrics = dict(
        n=len(tags),
        budget=budget,
        strategy=PRIMARY,
        reads=purchase.calls,
        rounds=len(queue.sizes),
        first=int((queue.depth > 0).sum()),
        further=int(np.maximum(0, queue.depth - 1).sum()),
        compact=len(p.leader),
        delivered=int((choices == 8).sum()),
        paid_pieces=purchase.active,
        paid_padded=purchase.padded,
        search=prepared - start,
        **p.metrics,
        proposal=offered - prepared,
        paid=purchase.elapsed,
        queue=decided - offered - purchase.elapsed,
        formatting=done - decided,
        service=done - start,
    )
    return Delivery(request, p, queue, purchase, replies, tags, choices, metrics)
