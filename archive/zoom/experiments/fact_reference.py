"""Independent, unmetered archive replay for live methods using the fast title route."""

import sys
from itertools import batched
from time import perf_counter

import orjson
import zstandard as zstd

from src.fact_answer import Dictionary
from src.fact_decide import Evidence
from src.fact_document import output
from src.fact_history import Registry
from src.fact_lists import deliver, fields, scores

from .fact_aliases import TRAIN_NAMES
from .fact_clock import LOCAL
from .fact_downstream import prepare
from .fact_history import REGISTRY
from .fact_lists import label
from .fact_more import retrieve
from .fact_roster import checked, stored
from .fact_stack import lexicon
from .fact_targets import CHEAP, DEEP
from .two_titles import get


def replay(name, size):
    current = name.split("_")[0]
    start = perf_counter()
    writers = ("flow128-4", "local128-4", DEEP) if size else (CHEAP, LOCAL)
    table = prepare(name, writers[0], writers[1:])
    history = Registry.load(REGISTRY)
    dictionary = Dictionary.load(TRAIN_NAMES)
    terms = lexicon()
    if not size:
        models = {m: get(label(current, m)) for m in writers}
        times = {m: retrieve(name, m) for m in writers}
    target = stored(name, "refsize" if size else "reference")
    tmp = target.with_suffix(".temporary.zst")
    with zstd.open(tmp, "wb") as save:
        for i, batch in enumerate(batched(checked(name, "shortcut_alias"), 128)):
            record = [{} for item in batch]
            for j, (p, _key, f) in enumerate(batch):
                article = Evidence.create(p, f, history, table)
                for k in writers:
                    record[j][k] = output(f, article.parts, article.peak(k), dictionary, history)
                if not size:
                    record[j]["novel"] = output(
                        f, article.parts, article.peak(CHEAP, False), dictionary
                    )
                    record[j]["none"] = output(f, article.parts, article.store, dictionary, history)
            if not size:
                for k, n, mode in ((CHEAP, 16, "flow"), (CHEAP, 4, "short"), (LOCAL, 16, "direct")):
                    info = [
                        fields(p, f, table[k], times[k], history, terms, n) for p, _t, f in batch
                    ]
                    probs = scores(models[k], info)
                    for j, ((_p, _t, f), row, score) in enumerate(
                        zip(batch, info, probs, strict=True)
                    ):
                        terms_chosen = tuple(
                            x.choose(r, dictionary, 0.5, n, True)
                            for x, r in zip(row, score, strict=True)
                        )
                        record[j][mode] = deliver(
                            f, [x.part for x in row], terms_chosen, dictionary, history
                        )
            for rec, (p, _t, _f) in zip(record, batch, strict=True):
                save.write(orjson.dumps((p.row.qid, rec)) + b"\n")
            if i % 16 == 0:
                print(name, size, i, round(perf_counter() - start, 3), flush=True)
    tmp.replace(target)
    print(name, size, round(perf_counter() - start, 3), flush=True)


if __name__ == "__main__":
    for job in sys.argv[2:]:
        replay(job, sys.argv[1] == "size")
