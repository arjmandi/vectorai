"""Input ceiling for natural composed questions. Development only, full context."""

import json
import resource
from time import perf_counter as clock

from hop_grade import prompts, result, support
from hop_prompts import respond
from hop_split import SPLIT, take
from surface_fit import MODEL, ROOT, checked
from surface_public import load, spans

from common import save_json


def main():
    start = clock()
    tok = checked()
    m = load(MODEL)
    info, r, raw = next(take(tok, json.loads(SPLIT.read_text()), "dev"))
    qs = prompts(r)
    t = clock()
    pred = respond(tok, raw, qs, lambda *a: spans(m, *a))
    dt = clock() - t
    score = result(tok, raw, raw, pred, support(tok, raw, r))
    print(
        info["i"],
        info["n"],
        [(x["truth"], x["predicted"], x["verified"]) for x in score["trace"]],
        flush=True,
    )
    save_json(
        ROOT / "hop-teacher.json",
        dict(
            source=info,
            score=score,
            read_s=dt,
            total_s=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
