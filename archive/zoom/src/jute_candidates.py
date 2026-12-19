"""Close and verify all count-specific proposals without reading annotations."""

import numpy as np

from .caraway_scope import Scope
from .chervil import original_spans
from .ginkgo import price
from .guten import check
from .jute import NEG, K, encode
from .mulberry import Page
from .oregano_answer import COLUMNS, RULES
from .oregano_field import Law


def cell(law, crop, count, d):
    check(1 <= count <= K)
    value = d.best[crop, count]
    if not np.isfinite(value):
        return ()
    intervals, score, _ = law.score(crop, d.path[crop, count - 1, :count])
    check(value == score)
    return intervals


def top(page, record, guard, law, d, old, idx, arm):
    values = d.best[:, 1:]
    crops = values.argmax(0)
    scores = encode(values[crops, np.arange(K)])
    priorities = crops * K + np.arange(K)
    words = np.full((K, K, 2), -1, "i")
    costs = np.full(K, -1, "i")
    for j, i in enumerate(crops):
        unit = cell(law, i, j + 1, d)
        if not unit:
            check(scores[j] == NEG)
            continue
        a, b = record.info["data"][i, :2]
        check(a <= unit[0][0] and unit[-1][1] <= b and page.witness(unit, 30))
        source = original_spans(page.ids, unit)
        check(np.array_equal(page.ids.searchsorted(np.asarray(source)), unit))
        words[j, : j + 1] = unit
        costs[j] = price(unit, guard)
    best = int(values.argmax())
    witness, count = divmod(best, K)
    header = arm * len(RULES)
    if scores.max() == NEG:
        check(old["sizes"][idx, header] == 0)
    else:
        check(old["sizes"][idx, header] == count + 1)
        check(old["witnesses"][idx, header] == witness)
        check(
            scores[count] == scores.max() and np.array_equal(old["word"][idx, header], words[count])
        )
        check(old["costs"][idx, header] == costs[count])
        check(values[witness, count] == old["scores"][idx, header, COLUMNS.index("raw")])
    return dict(scores=scores, key=priorities, words=words, costs=costs)


def candidates(records, old, idx):
    base = records[0]
    page = Page.from_reader(base)
    guard = Scope.make(base.bits, "wide")
    out = []
    for arm, p in enumerate(records):
        law = Law.from_reader(page, p)
        d = law.solve()
        law.check(d)
        out.append(top(page, p, guard, law, d, old, idx, arm))
    return {k: np.stack([v[k] for v in out]) for k in out[0]}
