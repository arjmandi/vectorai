"""Oracle-only failure diagnosis on the first development item. No eligible arms."""

import json
import resource
from time import perf_counter as clock

from hop_grade import prompts, support
from hop_prompts import expand
from hop_split import SPLIT, take
from surface_fit import MODEL, ROOT, checked
from surface_grade import decoded
from surface_public import load, spans

from common import save_json


def main():
    start = clock()
    tok = checked()
    m = load(MODEL)
    info, r, raw = next(take(tok, json.loads(SPLIT.read_text()), "dev"))
    qs = prompts(r)
    truth = support(tok, raw, r)
    ref = json.loads((ROOT / "hop-teacher.json").read_text())
    if ref["source"] != info:
        raise ValueError("Wrong pilot")
    original = ref["score"]["trace"]
    table = []
    for j, (s, item) in enumerate(zip(qs, truth, strict=True)):
        for labels in [False, True] if j > 1 else [False]:
            prev = [t["truth"] if labels else t["predicted"] for t in original[1:j]]
            query = expand(s, prev) if j else s
            for single in (False, True):
                if single:
                    lo, hi = item["lo"], item["hi"]
                else:
                    lo, hi = 0, len(raw)
                a, b = (spans(m, tok, raw[lo:hi], [query])[0] + lo).tolist()
                value = decoded(tok, raw[a:b]).strip()
                ok = int((a, b) in item["exact"] and value == item["answer"].strip())
                if not single and not labels and (a, b) != (original[j]["a"], original[j]["b"]):
                    raise ValueError("Baseline failed to reproduce")
                table.append(
                    dict(
                        j=j,
                        gold_previous=labels,
                        gold_support=single,
                        a=a,
                        b=b,
                        truth=item["answer"][:48],
                        predicted=value[:48],
                        exact=ok,
                    )
                )
                print(j, labels, single, ok, value[:48], flush=True)
    save_json(
        ROOT / "hop-lesion.json",
        dict(
            source=info,
            diagnostic=table,
            time_s=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
