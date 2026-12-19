"""One apparent first-choice win and four losses on development. Trace, intervene and refit."""

import hashlib
from time import perf_counter as clock

import numpy as np
import torch
from drop_data import align
from relation_assets import shared
from relation_blocks import collection
from relation_design import build
from relation_dev_report import entries
from relation_law import Flow, posterior
from relation_wire import tag
from surface_fit import ROOT
from surface_grade import decoded
from surface_public import context, embeddings

from common import save_json


def enumerate_errors(records):
    exclusive = []
    lost = []
    for i, rec in enumerate(records):
        arms = rec["outcomes"]
        controls = [set(r["sites"]) for k, r in arms.items() if k != "field"]
        own = set(arms["field"]["sites"])
        exclusive.extend([i, int(h)] for h in sorted(set.intersection(*controls) - own))
        lost.extend([i, int(h)] for h in sorted(own - set.union(*controls)))
    return dict(unique=exclusive, failures=lost)


def path(flow, steps=16, hold_message=False, hold_counts=False):
    """Split the difference from a frozen forcing along this nonlinear path."""
    dt = 3.0 / steps
    q = flow.local
    like = flow.like

    def counts(a):
        return flow.prior(a).clamp_min(1.0e-30).log()

    def attend(a):
        return flow.weight * flow.message(a)

    def prob(m, c):
        return (like + m + c).masked_fill(~flow.valid, -torch.inf).softmax(-1)

    ca = counts(q)
    ma = attend(q)
    initial = prob(ma, ca)

    def parts(y):
        a, b, c = y
        u = a + b + c
        mb = ma if hold_message else attend(u)
        cb = ca if hold_counts else counts(u)
        change = prob(mb, cb)
        m1 = prob(mb, ca)
        c1 = prob(ma, cb)
        return torch.stack(
            (
                initial - a,
                (m1 - initial + change - c1) * 0.5 - b,
                (c1 - initial + change - m1) * 0.5 - c,
            )
        )

    z = torch.zeros_like(q)
    y = torch.stack((q, z, z))
    for _ in range(steps):
        a = parts(y)
        b = parts(y + 0.5 * dt * a)
        c = parts(y + 0.5 * dt * b)
        d = parts(y + dt * c)
        y = y + dt / 6 * (a + 2 * (b + c) + d)
    return y


def inspect(r, doc, bank, sites):
    t = clock()
    m, tok, p, d, _, _, public = bank
    h = context(m, embeddings(m)[doc.ids])
    base = build(h, m, p, d, r["cap"])
    c = r["outcomes"]["field"]
    w, rate, pkt = base["candidates"][c["choice"]]
    wire = tag(w, "field")
    assert hashlib.sha256(wire).hexdigest() == c["sha256"]
    assert doc.uid == r["uid"]
    ref = p["groups"][pkt["g"]]
    scores = {}
    for mode in (
        "row",
        "once",
        "fast",
        "prior",
        "position",
        "single",
        "frozen",
        "stack",
        "deep",
        "tied",
        "field",
    ):
        q, _ = posterior(pkt, p, public, mode)
        scores[mode] = q
    labels = ref[np.arange(len(h)), scores["field"].argmax(1)]
    assert np.flatnonzero(labels != doc.ids).tolist() == c["sites"]
    aligned = align(tok, doc)
    records = []
    for i in sites:
        truth = np.flatnonzero(ref[i] == doc.ids[i])
        if not len(truth):
            raise ValueError("Unrepresented direction")
        j = int(truth[0])

        def winner(dist, position=i):
            a = dist[position].argmax()
            return decoded(tok, ref[position, a : a + 1])

        nearby = decoded(tok, doc.ids[max(0, i - 3) : i + 4])
        spans = [a["qid"] for a in aligned.question_rows if any(b <= i < e for b, e in a["spans"])]
        row = dict(
            site=i,
            word=decoded(tok, doc.ids[i : i + 1]),
            fragment=nearby,
            annotated=spans,
            slots=int(np.count_nonzero(pkt["signs"][i])),
            copies=int(np.count_nonzero(doc.ids == doc.ids[i])),
            region_size=int(np.count_nonzero(pkt["g"] == pkt["g"][i])),
            index=j,
            choices={k: winner(a) for k, a in scores.items()},
        )
        print(r["cap"], i, row, flush=True)
        records.append(row)
    with torch.inference_mode():
        field = Flow(pkt, p, public)
        all_parts = path(field)
        freeze_att = path(field, hold_message=True).sum(0)
        freeze_cnt = path(field, hold_counts=True).sum(0)
        orig = field.integrate(steps=16)
        gap = float((all_parts.sum(0) - orig).abs().max())
        assert gap < 1.0e-5
        ref64 = Flow(pkt, p, public, dtype=torch.float64).integrate(steps=16)
        frozen = field.solve("frozen")
        for row in records:
            i, j = row["site"], row["index"]
            # Compare the truth and the highest scoring incorrect choice at the deployed endpoint.
            outside = scores["field"][i].copy()
            outside[j] = -1
            alt = int(outside.argmax())

            def margin(t, site=i, good=j, bad=alt):
                return float(t[site, good] - t[site, bad])

            row["alternate"] = decoded(tok, ref[i, alt : alt + 1])
            row["split"] = dict(
                initial=margin(field.local),
                frozen=margin(frozen),
                base=margin(all_parts[0]),
                attention=margin(all_parts[1]),
                counts=margin(all_parts[2]),
                full=margin(orig),
                double=margin(ref64),
            )
            for name, q in (
                ("freeze_attention", freeze_att),
                ("freeze_counts", freeze_cnt),
                ("reference", ref64),
            ):
                row["choices"][name] = decoded(
                    tok, ref[i, int(q[i].argmax()) : int(q[i].argmax()) + 1]
                )
            row["margin"] = {k: margin(a) for k, a in scores.items()}
    return dict(
        uid=r["uid"],
        i=r["i"],
        cap=r["cap"],
        n=len(doc.ids),
        rate=rate,
        hash=c["sha256"],
        choice=c["choice"],
        time_s=clock() - t,
        identity_gap=gap,
        rows=records,
    )


def main():
    bank = shared()
    docs = collection(bank[1])[0]["dev"]
    summary = {}
    for cap, i, sites in [(1792, 3, [384]), (2048, 0, [122, 614, 971, 1073])]:
        all_entries = entries(cap)
        counts = enumerate_errors(all_entries)
        summary[str(cap)] = dict(events=counts, case=inspect(all_entries[i], docs[i], bank, sites))
    save_json(ROOT / "relation-paths.json", summary)


if __name__ == "__main__":
    main()
