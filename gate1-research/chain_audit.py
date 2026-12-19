"""Count unavoidable conflicts across paired *documents* with equal wire and question."""

import json

import numpy as np
from chains import CAP, METHODS, ROOT, SEEDS, generate

from common import save_json, verify
from grade import weights


def audit():
    rows = []
    identical = 0
    differences = 0
    total = 0
    for seed in SEEDS:
        stats = json.loads((ROOT / "chains" / f"{seed}.json").read_text())
        count = 0
        for side in range(2):
            packets = {}
            for b in range(2):
                for r in range(2):
                    for m in METHODS:
                        record = stats[f"{b}-{r}"][m][str(side)]
                        file = ROOT / "tmp" / "chains" / f"{seed}-{b}-{r}-{side}-{m}.bin"
                        wire = verify(file, record["sha256"]).read_bytes()
                        assert len(wire) == CAP and not any(wire[CAP - record["pad"] :])
                        packets[b, r, m] = wire
                        total += 1
            for m in METHODS:
                assert packets[0, 0, m] == packets[1, 0, m]
                assert (
                    packets[1, 0, m][32 : 32 + stats["1-0"][m][str(side)]["events"]]
                    == packets[1, 1, m][32 : 32 + stats["1-1"][m][str(side)]["events"]]
                )
                identical += 1
            _, first = generate(seed, side, False)
            _, second = generate(seed, side, True)
            for x, y in zip(first, second, strict=True):
                assert x.question == y.question and x.prefix == y.prefix and x.support == y.support
                count += int(x.answer != y.answer)
        differences += count
        assert count == 2 * (stats["0-0"]["ode"]["both"] - stats["1-0"]["ode"]["both"])
        rows.append(
            [
                stats["1-1"]["ode"]["both"] - stats["1-0"]["ode"]["both"],
                stats["1-1"]["ode"]["0"]["patch_bytes"],
            ]
        )
    w = weights(np.zeros(len(rows)), 89115)
    score = (w @ np.array(rows)) / (w.sum(1)[:, None] * [1.92, 1])
    out = dict(
        checked=total,
        equal_pairs_across_methods=identical,
        equal_pairs_per_method=identical // 4,
        conflicts=differences,
        questions_per_method=len(rows) * 2 * 2 * 192,
        repair_gain_pp=score[0, 0],
        mean_exception_bytes=score[0, 1],
        ci=np.quantile(score[1:, :], [0.025, 0.975], axis=0).tolist(),
    )
    print(out)
    save_json(ROOT / "chain-audit.json", out)


if __name__ == "__main__":
    audit()
