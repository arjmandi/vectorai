"""Audit generated IDs and quoted spans. Compare service costs on balanced test accounts."""

import argparse
import hashlib
import json

import numpy as np

from src.data import OUT
from src.title_choice import Predictor, buy, describe

from .accounts_data import CAPS, HOME, books, refs
from .accounts_metrics import normalize, rouge
from .common import write
from .draft_fit import drafts
from .phrase_inputs import expose
from .session_data import strength

SPLIT = "test"
BASE = HOME / "first"
TRIAL = BASE / "live"
EXTRACT = {"short": "first_bart", "tiny": "first_pegasus"}
CONTROLS = (
    "two_beams",
    "two_greedy",
    "lexical",
    "lexical_with_title",
    "bart",
    "pegasus",
    "bart_with_title",
    "pegasus_with_title",
    "pegasus_with_greedy_title",
    "bart_predicted50",
    "pegasus_predicted50",
    "bart_random50",
    "pegasus_random50",
)


def selection(n=64):
    eligible = refs(SPLIT)
    chosen = []
    for group in (False, True):
        ids = [j for j, ref in enumerate(eligible) if ref[1] and bool(ref[0]) == group]
        chosen += sorted(
            ids, key=lambda j: hashlib.sha256(f"timing-first:{j}".encode()).hexdigest()
        )[:n]
    return np.random.default_rng(34993).permutation(chosen).tolist()


def read(kind, subset, ids, partial=False):
    file = TRIAL / f"{kind}-{SPLIT}-{subset}.jsonl"
    data = list(map(json.loads, file.read_text().splitlines()))
    order = [x["index"] for x in data]
    assert order == ids[: len(order)] and (partial or len(order) == len(ids))
    expected = {f"{kind}_{v}" for v in ("greedy", "beam", "extract")}
    expected.update(["lexical"] if kind == "short" else ["tiny_hybrid", "tiny_hybrid_greedy"])
    result = {}
    for i, rec in enumerate(data):
        j = ids[i]
        rows = rec["rows"]
        assert [x["order"] for x in rows] == list(range(len(expected)))
        assert {x["method"] for x in rows} == expected
        for line in rows:
            assert line["index"] == j
            assert (
                line["seconds"] >= line["generation"] + line["forefront"] + line["editor"] - 1.0e-6
            )
            result.setdefault(line["method"], []).append(line)
    return result


def digest(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def parity(records, ids, documents):
    config = json.loads((OUT / "first.json").read_text())
    policy = json.loads((OUT / "first-title.json").read_text())
    addresses = json.loads((BASE / "addresses-test.json").read_text())
    data = []
    for kind, family in EXTRACT.items():
        key = kind + "_extract"
        if key not in records:
            continue
        model = Predictor(**policy[family])
        weights = strength(SPLIT, config["selection"][family])
        reference = drafts(SPLIT, kind, additional=True)
        changed = greedy = alias = quotes = 0
        deviation = []
        ixc = 0
        for i, line in enumerate(records[key]):
            j = ids[i]
            assert line["arm"] == config["selection"][family]
            a, b = addresses[str(j)][family]
            doc = documents[j]
            expected = [expose(doc, k) for k in (a, b)]
            quotes += line["quotes"] != expected
            z = describe(doc.body.split(), weights[j], a, b)
            deviation.append(abs(line["risk"] - float(model.predict(z))))
            g = records[kind + "_beam"][i]
            changed += g["fingerprint"] != digest(reference[j]["ids"])
            if kind == "tiny":
                for mode in ("tiny_hybrid", "tiny_hybrid_greedy"):
                    ixc += records[mode][i]["quotes"] != line["quotes"]
                alias += records["tiny_hybrid"][i]["fingerprint"] != g["fingerprint"]
                greedy += (
                    records["tiny_hybrid_greedy"][i]["fingerprint"]
                    != records["tiny_greedy"][i]["fingerprint"]
                )
        data.append(
            dict(
                model=kind,
                n=len(deviation),
                changed_tokens=changed,
                changed_quotes=quotes,
                changed_hybrid=ixc,
                changed_reuse=alias,
                changed_reuse_greedy=greedy,
                max_risk_error=max(deviation),
                mean_risk_error=np.mean(deviation),
            )
        )
    return data


def evaluate(records, ids, documents, truth):
    output = {}
    setup = []
    for key, rows in records.items():
        assert len(rows) == len(ids)
        stats = []
        for i, row in zip(ids, rows, strict=True):
            doc = documents[i]
            texts = ["", ""]
            if "quotes" in row:
                first, second = row["quotes"]
                for k, spans in enumerate([first, second]):
                    end = -1
                    for part in spans:
                        a, b = part["start"], part["end"]
                        assert (
                            0 <= a < b <= len(doc.body)
                            and a > end
                            and doc.body[a:b] == part["text"]
                        )
                        end = b
                    texts[k] = " ".join(part["text"] for part in spans)
                assert all(
                    any(v["start"] <= u["start"] and v["end"] >= u["end"] for v in second)
                    for u in first
                )
            if "generated" in row:
                texts[int(key.startswith("short_"))] = row["generated"]
            assert all(len(s.split()) <= limit for s, limit in zip(texts, CAPS, strict=True))
            scores = [
                rouge(normalize(s), normalize(t)) if s and t else 0.0
                for s, t in zip(texts, truth[i], strict=True)
            ]
            stats.append(
                [
                    *scores,
                    row["seconds"],
                    row.get("tokens", 0),
                    row["forefront"],
                    row["editor"],
                    row["generation"],
                    row.get("risk") or 0.0,
                ]
            )
        output[key] = np.asarray(stats)
        setup.append(
            dict(
                component=key,
                n=len(rows),
                seconds=sum(r["seconds"] for r in rows),
                load=rows[0]["load"],
                editors=rows[0]["readers"],
                first=sum(r["forefront"] for r in rows),
                editor=sum(r["editor"] for r in rows),
                generated=sum(r["generation"] for r in rows),
                tokens=sum(r.get("tokens", 0) for r in rows),
                bytes=sum(r["bytes"] for r in rows),
                p95=np.quantile([r["seconds"] for r in rows], 0.95),
            )
        )
    return output, setup


def mix(x, y, share):
    return x + (y - x) * np.asarray(share)[:, None]


def title(x, beam):
    a = x.copy()
    a[:, 0] = beam[:, 0]
    a[:, 2:7] += beam[:, 2:7]
    return a


def construct(components):
    a = components
    n = len(a["lexical"])
    plans = {}

    def submit(name, kind, v, selected=0):
        plans[name] = (kind, v, np.full(n, selected) if np.isscalar(selected) else selected)

    submit("lexical", "single", a["lexical"])
    submit("bart", "single", a["short_extract"])
    submit("pegasus", "single", a["tiny_extract"])
    for mode in ("beam", "greedy"):
        name = "two_beams" if mode == "beam" else "two_greedy"
        submit(name, "sum", title(a[f"short_{mode}"], a[f"tiny_{mode}"]), 1)
    submit("lexical_with_title", "sum", title(a["lexical"], a["tiny_beam"]), 1)
    submit("lexical_with_greedy_title", "sum", title(a["lexical"], a["tiny_greedy"]), 1)
    submit("bart_with_title", "sum", title(a["short_extract"], a["tiny_beam"]), 1)
    submit("bart_with_greedy_title", "sum", title(a["short_extract"], a["tiny_greedy"]), 1)
    submit("pegasus_with_title", "single", a["tiny_hybrid"], 1)
    submit("pegasus_with_greedy_title", "single", a["tiny_hybrid_greedy"], 1)
    submit("pegasus_repeated_encoder", "sum", title(a["tiny_extract"], a["tiny_beam"]), 1)
    for family, key in (("bart", "short_extract"), ("pegasus", "tiny_extract")):
        x = a[key]
        y = plans[f"{family}_with_title"][1]
        for pct in (25, 50, 75):
            k = round(n * pct / 100)
            predicted = buy(x[:, 7], k).astype(float)
            for tag, policy in (("predicted", predicted), ("random", np.full(n, k / n))):
                submit(
                    f"{family}_{tag}{pct}",
                    "branch replay" if tag == "predicted" else "expectation",
                    mix(x, y, policy),
                    policy,
                )
    return plans


def draws(active, reps):
    rng = np.random.default_rng(8719)
    n = len(active)
    counts = np.zeros((reps + 1, n))
    for mask in (active, ~active):
        m = int(mask.sum())
        assert m > 0
        counts[1:, mask] = rng.multinomial(m, np.full(m, 1 / m), size=reps)
    counts[0] = 1
    return counts


def summarize(plans, active, reps=5000):
    log = []
    total = draws(active, reps)
    valid = active.astype(float)
    stat = {}
    for method, (kind, u, policy) in plans.items():
        tiny = (total @ (u[:, 0] * valid)) / valid.sum()
        short = (total @ u[:, 1]) / len(u)
        paired = (total @ ((u[:, 0] + u[:, 1]) * 0.5 * valid)) / valid.sum()
        seconds = total @ u[:, 2]
        stat[method] = dict(
            seconds=seconds, tiny=tiny, short=short, equal=(tiny + short) * 0.5, paired=paired
        )
        log.append(
            dict(
                method=method,
                mode=kind,
                n=len(u),
                tiny_n=active.sum(),
                titles=policy.sum(),
                charged_title=policy[active].sum(),
                tokens=u[:, 3].sum(),
                first=u[:, 4].sum(),
                editor=u[:, 5].sum(),
                generation=u[:, 6].sum(),
                avg=seconds[0] / len(u),
                **{k: v[0] for k, v in stat[method].items()},
            )
        )
    diff = []
    for name, m in stat.items():
        for control in CONTROLS:
            if control == name:
                continue
            for key, score in m.items():
                reference = stat[control][key]
                ratio = key == "seconds"
                b = reference / score if ratio else score - reference
                low, high = np.quantile(b[1:], [0.025, 0.975])
                diff.append(
                    dict(
                        method=name,
                        base=control,
                        metric=key,
                        unit="factor" if ratio else "difference",
                        value=b[0],
                        low=low,
                        high=high,
                    )
                )
    return log, diff


def run(n, partial):
    ids = selection(n)
    records = read("short", n, ids, partial)
    if not partial or (TRIAL / f"tiny-test-{n}.jsonl").is_file():
        records.update(read("tiny", n, ids, partial))
    docs = books(SPLIT)
    truth = refs(SPLIT)
    checks = parity(records, ids, docs)
    print(checks, flush=True)
    if partial:
        m = min(map(len, records.values()))
        evaluate({k: v[:m] for k, v in records.items()}, ids[:m], docs, truth)
        print("Checked", m, flush=True)
        return
    features, setup = evaluate(records, ids, docs, truth)
    keep = np.array([bool(truth[i][0]) for i in ids])
    assert keep.sum() == n and all(truth[i][1] for i in ids)
    log, differences = summarize(construct(features), keep)
    write("first_bills_parity", checks)
    write("first_bills_components", setup)
    write("first_bills", log)
    write("first_bills_diff", differences)
    for row in log:
        print(row["method"], round(row["seconds"], 3), round(row["equal"], 5))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    p.add_argument("--n", type=int, default=64)
    opt = p.parse_args()
    run(opt.n, opt.partial)
