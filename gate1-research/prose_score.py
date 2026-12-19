"""All 40 excerpts. Only public priors, frozen head and one packet reach each child."""

import resource

import numpy as np
from factor_lab import CAP, ROOT, clock
from natural_code import HEADER, METHODS, encode
from natural_fit import write_ids
from natural_score import isolated, prior
from prose_data import HOME, SOURCES, SPAN, encoder, excerpt, hidden, manifest, tokenizer

import frame_code
from common import digest, save_json
from frame_fit import asset as prefix_asset
from frame_isolate import run
from lexical_read import classify
from lexical_score import NEG
from lexical_static import choose
from particles_data import HEAD, asset, compress, frame

PACKETS = ROOT / "tmp" / "prose"
STAGES = ("original", "edited")


def packets(y, frm, head):
    ref = prefix_asset("prefix_full")
    table = np.load(ref).astype(float)
    start = clock()
    ids, _ = choose(y, table, (CAP - frame_code.HEADER.size) * 8)
    wire = frame_code.encode(ids, y.shape[1], CAP)
    used = frame_code.HEADER.size + frame_code.HEADER.unpack_from(wire)[-2]
    yield "prefix_full", wire, ref, used, clock() - start
    for p in (0, 1):
        _, bank = prior(p, "identity")
        start = clock()
        ids = write_ids(y, bank["centers"], bank["frequency"], p, frm, head, CAP)
        choose_s = clock() - start
        for m in METHODS:
            model, params = prior(p, m)
            for k in ("frequency", "centers"):
                np.testing.assert_array_equal(bank[k], params[k])
            start = clock()
            wire = encode(ids, params["frequency"], p, m, CAP)
            elapsed = choose_s + clock() - start
            if m == "identity":
                body = wire[32:]
            else:
                assert body == wire[32:]
            yield f"{p}_{m}", wire, model, 32 + HEADER.unpack_from(wire)[7], elapsed


def evaluate(y, frm, head, tag, root=PACKETS):
    for method, wire, model, used, fit in packets(y, frm, head):
        file = root / f"{tag}-{method}.bin"
        assert len(wire) == CAP and used <= CAP and not any(wire[used:])
        file.write_bytes(wire)
        cost = dict(
            method=method,
            wire_sha=digest(file),
            cap=CAP,
            used=used,
            fit_s=fit,
            prior_bytes=model.stat().st_size,
            writer_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        if method == "prefix_full":
            start = clock()
            _, x, pred, _ = run(file.read_bytes(), model)
            cost.update(wall_s=clock() - start)
        else:
            r, wall = isolated(file, model)
            x, pred = r["x"], r["ids"]
            cost.update(
                wall_s=wall,
                read_s=float(r["read"]),
                solve_s=float(r["solve"]),
                reader_peak=int(r["peak"]),
            )
        assert x.shape == y.shape and np.isfinite(x).all()
        yield cost, x, pred
    yield dict(method="teacher"), y, classify(compress(y, frm), head)


def grade(y, x, ids, pred, neg, spans, supported):
    hit = ids == pred
    a, b = np.isin(ids, neg), np.isin(pred, neg)
    stats = dict(
        n=len(ids),
        hit=int(hit.sum()),
        sse=float(np.sum((y - x) ** 2)),
        energy=float(np.sum(y**2)),
        unsupported=int((~supported).sum()),
        markers=int(a.sum()),
        marker_hit=int((hit & a).sum()),
        marker_add=int((b & ~a).sum()),
        marker_sub=int((a & b & ~hit).sum()),
        distinct=len(np.unique(pred)),
    )
    for w in SPAN:
        stats[f"exact{w}"] = sum(int(hit[left:r].all()) for left, r in spans[w])
    return stats


def pair_grade(targets, preds, tok):
    a, b = targets
    x, y = preds
    mask = a != b
    both = (x == a) & (y == b)
    sites = np.flatnonzero(mask)
    windows = sites[(sites >= 2) & (sites + 2 < len(a))]
    bad = sites[~both[sites]]
    first = {}
    if len(bad):
        j = bad[0]
        first = dict(
            index=int(j),
            required=[tok.id_to_token(int(v[j])) for v in (a, b)],
            recovered=[tok.id_to_token(int(v[j])) for v in (x, y)],
        )
    return dict(
        pairs=len(sites),
        both=int(np.sum(mask & both)),
        sensitive=int(np.sum(mask & (x != y))),
        collateral=int(np.sum(~mask & (x != y))),
        windows=len(windows),
        both_window=sum(int(both[i - 2 : i + 3].all()) for i in windows),
        first=first,
    )


def measure(i, hashes, tok, model, frm, head, neg):
    info, targets, spans = excerpt(i, tok, hashes)
    rows = {}
    preds = {}
    costs = []
    for stage, ids in zip(STAGES, targets, strict=True):
        t = clock()
        y = hidden(ids, tok, model)
        costs.append(clock() - t)
        for cost, x, pred in evaluate(y, frm, head, f"{i:02}-{stage}"):
            m = cost["method"]
            supported = head[-1, ids] > -1e7
            outcome = grade(y, x, ids, pred, neg, spans, supported)
            rows.setdefault(m, {})[stage] = {**outcome, **cost}
            preds.setdefault(m, []).append(pred)
        del x, y
    for m in rows:
        rows[m]["pair"] = pair_grade(targets, preds[m], tok)
    return dict(**info, encoder_s=costs, rows=rows)


def main():
    HOME.mkdir(parents=True, exist_ok=True)
    PACKETS.mkdir(parents=True, exist_ok=True)
    hashes = manifest()
    tok = tokenizer()
    model = encoder()
    frm = frame()
    head = np.load(asset(HEAD))
    neg = np.array([tok.token_to_id(t) for t in NEG])
    for n, i in enumerate(SOURCES, 1):
        out = HOME / f"{i:02}.json"
        if out.exists():
            continue
        t = clock()
        data = measure(i, hashes, tok, model, frm, head, neg)
        save_json(out, data)
        keys = ("1_ode", "1_stack", "teacher")
        print(
            f"{n}/{len(SOURCES)} source {i} {clock() - t:.2f}s edits {data['edits']}",
            [
                (m, data["rows"][m]["original"]["hit"], data["rows"][m]["pair"]["both"])
                for m in keys
            ],
            flush=True,
        )


if __name__ == "__main__":
    main()
