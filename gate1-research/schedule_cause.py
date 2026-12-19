"""Which sender changes the adverb? Intervene on precise edges and integrate again."""

import json
from time import perf_counter as clock

import numpy as np
import torch
from margin_report import shared
from polarity_wire import marker, read
from schedule_law import Schedule
from scope_pilot import DEST
from scope_sources import prepare
from surface_fit import ROOT, checked

from common import save_json, verify


class Intervention(Schedule):
    def config(self, recipient, block, senders):
        self.target_site = recipient
        self.block = block
        self.source = list(senders)
        self.trace = []

    def terms(self, q):
        base, signal = super().terms(q)
        j = self.target_site
        altered = q
        if self.block:
            altered = q.clone()
            altered[self.source] = self.local[self.source]
        if "count" in self.block:
            base = base.clone()
            base[j] = self.like[j] + self.prior(altered)[j].clamp_min(1.0e-30).log()
        if "attention" in self.block:
            signal = signal.clone()
            x = self.states(altered).unsqueeze(0)
            message = self.net(self.guide, self.center[None], x, self.graph)
            signal[j] = self.directions[j] @ message[0, j]
        if len(self.trace) % 4 == 0:
            self.trace.append((base[j].clone(), signal[j].clone(), q[j].clone()))
        else:
            self.trace.append(None)
        return base, signal


def main():
    start = clock()
    torch.set_num_threads(1)
    tok = checked()
    p, public = shared()
    docs, meta = prepare(tok)
    raw = docs["dev"][1]["markers"]
    previous = json.loads((ROOT / "scope-dev-writes.json").read_text())["cases"]
    row = next(r for r in previous if r["i"] == 1 and r["version"] == "markers" and r["cap"] == 448)
    sha = row["files"]["standard"]["field"]
    blob = verify(DEST / "1-markers-448" / "standard-field", sha).read_bytes()
    pkt, _ = read(blob, p, marker(tok))
    m = Intervention(pkt, p, public)
    j = meta["dev"][1]["spans"]["adv"][0][0]
    group = m.rows.numpy()
    ids = group[j]
    same = [int(i) for i in np.flatnonzero(pkt["g"] == pkt["g"][j]) if i != j]
    target = int(np.flatnonzero(ids == raw[j])[0])
    rival = int(np.flatnonzero(ids == tok.encode(" plenty", add_special_tokens=False).ids[0])[0])

    def word(k):
        return tok.decode([int(k)])

    def measure(profile, block="", senders=(), n=8):
        m.config(j, block, senders)
        q = m.evolve(profile, n)
        actual = group[np.arange(len(q)), q.numpy().argmax(1)]
        return dict(
            profile=profile,
            block=block,
            senders=senders if len(senders) < 40 else "all",
            choice=word(actual[j]),
            correct=int((actual == raw).sum()),
            gap=float(q[j, target] - q[j, rival]),
            right=float(q[j, target]),
            wrong=float(q[j, rival]),
            n=n,
        ), actual

    reports = []
    with torch.inference_mode():
        for key in ("rise", "fall", "full"):
            ref, y = measure(key, n=32)

            def contrast(v):
                return float(v[target] - v[rival])

            trace = [
                dict(
                    t=3 * k / 32, likelihood_count=contrast(a), message=contrast(b), gap=contrast(x)
                )
                for k, (a, b, x) in enumerate(m.trace[::4])
            ]
            rows = [measure(key)[0]]
            for block in ("count", "attention", "count+attention"):
                rows.append(measure(key, block, range(len(raw)))[0])
            rows.append(measure(key, "count+attention", same)[0])
            singles = []
            for k in sorted(set(same + list(range(j - 3, j)) + list(range(j + 1, j + 4)))):
                item, _ = measure(key, "count+attention", [k])
                item.update(source=word(raw[k]), observed=word(y[k]), same_region=k in same)
                singles.append(item)
            top = max(singles, key=lambda r: abs(r["gap"] - rows[0]["gap"]))
            for block in ("count", "attention", "count+attention"):
                rows.append(measure(key, block, top["senders"], 32)[0])
            reports.append(
                dict(
                    profile=key, reference=ref, trace=trace, interventions=rows, individual=singles
                )
            )
            print(key, ref, top, flush=True)
    save_json(
        ROOT / "schedule-cause.json",
        dict(
            i=1,
            version="markers",
            cap=len(blob),
            digest=sha,
            recipient=j,
            truth=word(raw[j]),
            same=same,
            reports=reports,
            elapsed_s=clock() - start,
        ),
    )


if __name__ == "__main__":
    main()
