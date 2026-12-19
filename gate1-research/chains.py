"""Paired changes with no nine-row blocks. Generate inputs only inside the evaluator."""

import json
import resource

import numpy as np
from factor_lab import ROOT, clock, heads, isolated
from memory_fit import fields
from owner import train
from owner_code import METHODS, encode, solve

from common import digest, save_csv, save_json, verify
from evaluate import predict, score_facts
from grade import weights
from hidden import PROJECTION, contextual
from interpreter import ITEMS, RECIPIENTS, decode
from pairs import GIVE, TAKE
from stories import Question, parse

SEEDS = tuple(range(565100, 565132))
CAP = 2048


def generate(seed, side, broken):
    rng = np.random.default_rng(seed)
    lines = []
    qs = []
    for j in range(32):
        chains = []
        for item in ITEMS:
            person = (int(rng.integers(4)) + side * int(rng.integers(1, 4))) % 4
            rows = [f"{RECIPIENTS[person]} {rng.choice(TAKE)} the {item} there."]
            n = int(rng.integers(3, 11))
            cut = int(rng.integers(1, n + 1)) if rng.random() < 0.5 else -1
            for k in range(1, n + 1):
                jump = int(rng.integers(1, 4))
                if broken and k == cut:
                    person = (person + jump) % 4
                nxt = (person + int(rng.integers(1, 4))) % 4
                rows.append(
                    f"{RECIPIENTS[person]} {rng.choice(GIVE)} the {item} to {RECIPIENTS[nxt]}."
                )
                person = nxt
            chains.append(rows)
        last = [None] * 3
        for i in rng.permutation(np.repeat(np.arange(3), list(map(len, chains)))):
            last[i] = len(lines)
            lines.append(chains[i].pop(0))
        for item, i in zip(ITEMS, last, strict=True):
            f = parse(lines[i])
            for role, target in [("gave", f.person), ("received", f.recipient)]:
                qs.append(Question(f"Who {role} the {item}?", len(lines), target, (i,), j))
    return lines, qs


def assets():
    head, _ = heads()
    model = train(5, head)
    source = ROOT / "tmp" / "chain-prior.npz"
    np.savez(source, **model)
    vocab = sorted(
        {
            s
            for seed in SEEDS
            for side in range(2)
            for broken in range(2)
            for s in generate(seed, side, broken)[0]
        }
    )
    with np.load(
        verify(
            PROJECTION, json.loads(open("results/shared.json").read())[PROJECTION.name]["sha256"]
        )
    ) as proj:
        start = clock()
        z = (contextual(vocab) - proj["center"]) @ proj["basis"]
        seconds = clock() - start
    assert decode(z, head) == list(map(parse, vocab))
    save_json(
        ROOT / "chain-assets.json",
        dict(
            encoder_s=seconds,
            types=len(vocab),
            model_sha=digest(source),
            bytes=source.stat().st_size,
        ),
    )
    return source, model, head, dict(zip(vocab, z, strict=True))


def run():
    source, model, h, lookup = assets()
    root = ROOT / "chains"
    with isolated("owner_code", source) as client:
        for seed in SEEDS:
            dest = root / f"{seed}.json"
            if dest.exists():
                continue
            entries = {}
            for broken in range(2):
                answers = {}
                verified = {}
                first = None
                for side in range(2):
                    lines, qs = generate(seed, side, broken)
                    y = np.stack([lookup[s] for s in lines])
                    truth = list(map(parse, lines))
                    assert all(
                        answer.answer == q.answer and answer.evidence == q.support
                        for answer, q in zip(predict(truth, qs), qs, strict=True)
                    )
                    if side:
                        assert first is not None
                        assert all(
                            a.question == b.question
                            and a.support == b.support
                            and a.answer != b.answer
                            for a, b in zip(first, qs, strict=True)
                        )
                    else:
                        first = qs
                    for repair in range(2):
                        key = f"{broken}-{repair}"
                        group = entries.setdefault(key, {})
                        body = None
                        for m in METHODS:
                            start = clock()
                            wire, meta = encode(fields(y, h), model, m, CAP, repair=repair)
                            sec = clock() - start
                            assert (
                                len(wire) == CAP
                                and meta["header"]
                                + meta["events"]
                                + meta["location_bytes"]
                                + meta["pad"]
                                + meta["patch_bytes"]
                                == CAP
                            )
                            if body is not None:
                                assert body == wire[32:]
                            body = wire[32:]
                            file = ROOT / "tmp" / "chains" / f"{seed}-{key}-{side}-{m}.bin"
                            file.parent.mkdir(parents=True, exist_ok=True)
                            file.write_bytes(wire)
                            r = client.request(file.read_bytes())
                            actual = decode(r["z"], h)
                            preds = predict(actual, qs)
                            s = score_facts(actual, truth, qs, preds)
                            ok = s[:, 3].astype(bool)
                            result = group.setdefault(m, {})
                            detail = dict(
                                **meta,
                                fit_s=sec,
                                read_s=float(r["read_s"]),
                                solve_s=float(r["solve_s"]),
                                reader_peak=int(r["reader_peak"]),
                                writer_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                sha256=digest(file),
                                strict=int(ok.sum()),
                                n=len(lines),
                                facts=sum(a == b for a, b in zip(truth, actual, strict=True)),
                                sse=float(np.sum((y - r["z"]) ** 2)),
                                energy=float(np.sum(y * y)),
                            )
                            if seed == SEEDS[0] and m == "ode":
                                detail["reference_equal"] = bool(
                                    np.array_equal(solve(wire, model, True), r["z"])
                                )
                            if not ok.all():
                                i = int(np.flatnonzero(~ok)[0])
                                pos = qs[i].support[0]
                                detail["failure"] = [lines[pos], vars(qs[i]), preds[i], actual[pos]]
                            if side == 0:
                                verified[repair, m] = ok
                                answers[repair, m] = [a.answer for a in preds]
                            else:
                                result["both"] = int((ok & verified[repair, m]).sum())
                                result["changed"] = sum(
                                    a != b.answer
                                    for a, b in zip(answers[repair, m], preds, strict=True)
                                )
                            result[str(side)] = detail
            save_json(dest, entries)
            print(seed, "complete", flush=True)
    summarize()


def summarize():
    rows = []
    contrasts = []
    w = weights(np.zeros(len(SEEDS)), 89115)
    data = [json.loads((ROOT / "chains" / f"{s}.json").read_text()) for s in SEEDS]
    for b in range(2):
        for r in range(2):
            metrics = {}
            for m in METHODS:
                entries = [x[f"{b}-{r}"][m] for x in data]
                both = np.array([e["both"] for e in entries])

                def totals(field, entries=entries):
                    return np.array([e["0"][field] + e["1"][field] for e in entries])

                scores = {
                    "both": (w @ both) / (192 * w.sum(1)),
                    "rrse": np.sqrt((w @ totals("sse")) / (w @ totals("energy"))),
                }
                metrics[m] = scores
                rows.append(
                    dict(
                        broken=b,
                        repair=r,
                        method=m,
                        sources=len(data),
                        pairs=192 * len(data),
                        both=both.sum(),
                        changed=sum(x["changed"] for x in entries),
                        n=totals("n").sum(),
                        facts=totals("facts").sum(),
                        rrse=100 * scores["rrse"][0],
                        patches=totals("patch_bytes").mean() / 2,
                        events=totals("events").mean() / 2,
                        padding=totals("pad").mean() / 2,
                        fit_ms=totals("fit_s").mean() * 500,
                        read_ms=totals("read_s").mean() * 500,
                    )
                )
            for metric, sign in [("both", 1), ("rrse", -1)]:
                for group, others in [("best", ("scan", "one", "off")), ("one", ("one",))]:
                    a = metrics["ode"][metric]
                    static = np.stack([metrics[m][metric] for m in others])
                    idx = (sign * static).argmax(0)
                    rival = static[idx, np.arange(len(idx))]
                    delta = sign * 100 * (a - rival)
                    lo, hi, adjlo, adjhi = np.quantile(
                        delta[1:], [0.025, 0.975, 0.025 / 8, 1 - 0.025 / 8]
                    )
                    contrasts.append(
                        dict(
                            broken=b,
                            repair=r,
                            metric=metric,
                            group=group,
                            rival=others[idx[0]],
                            score=100 * a[0],
                            best=100 * rival[0],
                            gain=delta[0],
                            lo=lo,
                            hi=hi,
                            adjusted_lo=adjlo,
                            adjusted_hi=adjhi,
                        )
                    )
    save_csv(ROOT / "chain-comparisons.csv", contrasts)
    save_csv(ROOT / "chain-scores.csv", rows)


if __name__ == "__main__":
    run()
