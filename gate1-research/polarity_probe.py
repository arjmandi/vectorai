"""Trace literal negation substitutions at a previously seen position. No held outcomes."""

import json
from time import perf_counter as clock

import numpy as np
import torch
from angular_wire import read
from counter_data import split
from counter_packets import filename
from counter_reader import compatible, probability
from counter_screen import RATES
from margin_report import shared
from relation_law import Flow
from surface_fit import ROOT, checked
from surface_grade import decoded

from common import save_csv, save_json, verify

WORDS = (
    "not",
    "n't",
    "never",
    "no",
    "without",
    "neither",
    "nor",
    "nothing",
    "none",
    "cannot",
    "nowhere",
    "nobody",
)
MODES = ("prior", "row", "fast", "position", "single", "frozen", "stack", "tied", "field")


def marker(tok):
    return np.array(
        [
            tok.decode([j], skip_special_tokens=False).strip().casefold() in WORDS
            for j in range(tok.get_vocab_size())
        ]
    )


def grades(ids, source, negative, at):
    required = negative[source]
    said = negative[ids]
    return dict(
        n=len(source),
        correct=int((ids == source).sum()),
        required=int(required.sum()),
        said=int(said.sum()),
        kept=int((required & (ids == source)).sum()),
        lost=int((required & ~said).sum()),
        added=int((~required & said).sum()),
        alternative=int((required & said & (source != ids)).sum()),
        edited=int((ids[at] == source[at]).sum()),
    )


def explain(pkt, p, public, tok, raw, i):
    a = Flow(pkt, p, public, dtype=torch.float64)
    ids = a.rows[i].numpy()
    yes = int(np.flatnonzero(ids == raw.ids[i])[0])
    wrong = int(np.flatnonzero(ids == tok.encode(" not", add_special_tokens=False).ids[0])[0])

    def delta(v):
        return float(v[i, yes] - v[i, wrong])

    def prob(z):
        return dict(correct=float(z[i, yes]), negator=float(z[i, wrong]))

    with torch.inference_mode():
        like = delta(a.like)
        base = delta(a.p0.log())
        occ = delta(a.prior(a.local).log())
        context = a.weight * delta(a.message(a.local))
        both = a.target(a.local)
        evidence = dict(
            log_likelihood=like,
            prior=base,
            count_at_start=occ,
            attention_at_start=context,
            prior_total=like + base,
            count_total=like + occ,
            attention_total=like + base + context,
            joint_total=like + occ + context,
            actual=delta(both.log()),
        )
        assert abs(evidence["actual"] - evidence["joint_total"]) < 1e-8
        forward = {
            mode: prob(a.solve(mode))
            for mode in ("prior", "single", "frozen", "copy", "text", "field", "tied")
        }
    keep = compatible(p, pkt)[i]
    return dict(
        position=i,
        correct=decoded(tok, raw.ids[i : i + 1]),
        other=decoded(tok, ids[wrong : wrong + 1]),
        fragment=decoded(tok, raw.ids[max(i - 3, 0) : i + 4]),
        signs=int(np.count_nonzero(pkt["signs"][i])),
        compatible=[tok.decode([int(j)], skip_special_tokens=False) for j in ids[keep]],
        region=int(pkt["g"][i]),
        evidence=evidence,
        forward=forward,
    )


def main():
    start = clock()
    torch.set_num_threads(1)
    tok = checked()
    neg = marker(tok)
    p, public = shared()
    stages = json.loads((ROOT / "counter-screen.json").read_text())
    docs, spec = split(tok)
    reports = []
    cases = []
    screens = []
    for rec in stages["records"]:
        i, c = rec["i"], rec["cap"]
        assert c in RATES
        at = spec["dev"]["rows"][i]["positions"]
        for side, raw in zip(("before", "after"), docs["dev"][i], strict=True):
            info = rec[side]
            w = verify(filename(i, c, side), info["digest"]).read_bytes()
            pkt = read(w, p)
            group = p["groups"][pkt["g"]]
            match = compatible(p, pkt)
            vulnerable = neg[group].any(1)
            both = (neg[group] & match).any(1) & (~neg[group] & match).any(1)
            screens.append(
                dict(
                    i=i,
                    cap=c,
                    side=side,
                    n=len(raw.ids),
                    exposed=int(vulnerable.sum()),
                    competing=int(both.sum()),
                    true_negative=int(neg[raw.ids].sum()),
                )
            )
            if i == 1 and side == "before" and c == 768:
                trace = explain(pkt, p, public, tok, raw, 159)
                print(trace, flush=True)
            for k in MODES:
                q, _ = probability(pkt, p, public, k)
                ids = group[np.arange(len(group)), q.argmax(1)]
                if k in info["outcomes"]:
                    assert np.flatnonzero(ids != raw.ids).tolist() == info["outcomes"][k]["wrong"]
                reports.append(
                    dict(i=i, cap=c, side=side, method=k, **grades(ids, raw.ids, neg, at))
                )
                for j in np.flatnonzero(neg[ids] != neg[raw.ids]):
                    row = dict(
                        i=i,
                        cap=c,
                        side=side,
                        method=k,
                        j=int(j),
                        truth=decoded(tok, raw.ids[j : j + 1]),
                        prediction=decoded(tok, ids[j : j + 1]),
                        feasible=bool(both[j]),
                        signs=int(np.count_nonzero(pkt["signs"][j])),
                    )
                    cases.append(row)
        print(i, c, round(clock() - start, 1), flush=True)
    save_csv(ROOT / "polarity-counts.csv", reports)
    save_csv(ROOT / "polarity-screen.csv", screens)
    save_json(
        ROOT / "polarity-probe.json",
        dict(trace=trace, words=list(WORDS), cases=cases, elapsed_s=clock() - start),
    )


if __name__ == "__main__":
    main()
