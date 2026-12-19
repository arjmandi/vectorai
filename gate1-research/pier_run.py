"""One original story and its counterfactual, independently encoded under the frozen rules."""

import json

from pier_story import HERE, REQUESTS, document
from qa_direct_fit import assets
from qa_isolate import worker
from qa_metrics import word_flags
from qa_pilot import objects
from qa_rate import combine
from qa_run import lock, names, passage
from qa_train import learned

from common import save_json, verify

MODES = ("field", "local", "once", "stack", "iter16")
CAP = 2048


def main():
    m, reader, p, tok = objects()
    p = combine(p)
    models = m, reader, p, tok, learned(), assets(), word_flags(tok)
    receipt = lock()
    report = {}
    with worker() as client:
        for i, v in enumerate(("before", "after")):
            doc = document(tok, i)
            path, folder = names("pier", i, CAP)
            data = passage("pier", i, CAP, doc, client, models, receipt)
            if data is None:
                data = json.loads(path.read_text())
            print(v, doc.uid, data["questions"], data["source_bytes"], flush=True)
            out = report[v] = {}
            for k, r in data["outcomes"].items():
                print(k, r["top1"], r["verified"], r["exact"], r["sse"], flush=True)
                if k not in MODES:
                    continue
                queries = [q["question"] for q in doc.question_rows]
                packet = verify(folder / k, r["sha256"]).read_bytes()
                trial = client.ask(packet, queries)
                rows = []
                for q, (a, b), rr in zip(
                    doc.question_rows, trial["positions"], r["trace"], strict=True
                ):
                    predicted = tok.decode(trial["ids"][a:b].tolist(), skip_special_tokens=False)
                    assert rr["range"] == [a, b]
                    expect = q["answers"][0]
                    rows.append(
                        dict(
                            question=q["question"],
                            expected=expect,
                            predicted=predicted,
                            target=q["spans"][0],
                            returned=rr["range"],
                            verified=rr["verified"],
                            exact=rr["exact"],
                        )
                    )
                out[k] = rows
        pairs = [j for j, (_, _, a, b) in enumerate(REQUESTS) if a != b]
        report["pairs"] = {}
        for k in data["outcomes"]:
            ok = [
                json.loads(names("pier", i, CAP)[0].read_text())["outcomes"][k]["trace"]
                for i in (0, 1)
            ]
            report["pairs"][k] = dict(
                n=len(pairs),
                verified=sum(ok[0][j]["verified"] * ok[1][j]["verified"] for j in pairs),
                exact=sum(ok[0][j]["exact"] * ok[1][j]["exact"] for j in pairs),
            )
    save_json(HERE / "pier-results.json", report)


if __name__ == "__main__":
    main()
