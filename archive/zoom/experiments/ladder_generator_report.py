"""Same-paper comparison to the full article input given to the four-bit generator."""

import numpy as np
import orjson
import pandas as pd

from src.data import CACHE, RESULTS
from src.overview import BUDGETS, overlap, tokens

from .common import write
from .ladder_data import MAIN, ROOT
from .ladder_report import load, paired
from .ladder_views import LEVELS

READERS = (
    "old_local",
    "old_local_free",
    "old_strict",
    "word_strict",
    "word_guard",
    "word_free",
    "edit_selected",
    "edit_direct",
    "edit_projection",
    "edit_selected_free",
)
MODES = ("qwen_original", "qwen_length")


def run():
    manifest = pd.read_csv(RESULTS / "ladder_generate_cases.csv", dtype={"id": str})
    cases = orjson.loads((CACHE / "gen_ladder_outputs.json").read_bytes())
    selection = [r["item"] for r in cases]
    assert len(cases) == 96 and selection == manifest.id.tolist()
    gold = {
        r["id"]: r["targets"]
        for part in MAIN
        for r in orjson.loads((ROOT / f"text-{part}.json").read_bytes())
    }
    rows = []
    bill = []
    details = []
    for r in cases:
        k = r["item"]
        assert len(r["answers"]) == 6
        for g, model in enumerate(MODES):
            readings = r["answers"][3 * g : 3 * g + 3]
            counts = []
            scores = []
            for j, u in enumerate(readings):
                words = u["text"].split()
                visible = words[: BUDGETS[j]]
                label = tokens(gold[k][j])
                a, b, c = overlap(tokens(" ".join(visible)), label)
                uncut = overlap(tokens(u["text"]), label)[2]
                counts.append(len(visible))
                scores.append([a, b, c])
                details.append(
                    dict(
                        id=k,
                        method=model,
                        level=j,
                        words=len(visible),
                        raw=len(words),
                        excess=int(len(words) > len(visible)),
                        r1=a,
                        r2=b,
                        rl=c,
                        uncut=uncut,
                    )
                )
            s = np.asarray(scores)
            rows.append(
                dict(
                    id=k,
                    method=model,
                    macro=s[:, 2].mean(),
                    r1=s[:, 0].mean(),
                    r2=s[:, 1].mean(),
                    **dict(zip(LEVELS, s[:, 2], strict=True)),
                    **{f"words_{j}": v for j, v in enumerate(counts)},
                )
            )
        bill.append(
            dict(
                id=k,
                prefix=r["shared"],
                input=sum(x["input"] for x in r["answers"]),
                output=sum(x["generated"] for x in r["answers"]),
                peak=max(x["peak_gb"] for x in r["answers"]),
                all_six=r["seconds"],
                original_with_prefill=sum(x["seconds"] for x in r["answers"][:3]),
                initial_to_first=r["answers"][0]["first_token_s"],
                length_after_reuse=sum(x["seconds"] for x in r["answers"][3:]),
            )
        )
    data = load(parts=MAIN)
    control = data[data.id.isin(selection) & data.method.isin(READERS)]
    assert len(control) == len(selection) * len(READERS)
    machine = pd.DataFrame(rows)
    joint = pd.concat([machine, control[machine.columns]], ignore_index=True)
    summary = joint.drop(columns=["id"]).groupby("method").mean().reset_index()
    summary["n"] = len(cases)
    print(summary.round(5).to_string(index=False), flush=True)
    q = [(a, b) for a in READERS for b in MODES]
    q.append((MODES[1], MODES[0]))
    write("ladder_generator_diff", paired(joint, "primary96", q))
    summary.to_csv(RESULTS / "ladder_generator.csv", index=False)
    write("ladder_generator_bills", bill)
    write("ladder_generator_outputs", details)


if __name__ == "__main__":
    run()
