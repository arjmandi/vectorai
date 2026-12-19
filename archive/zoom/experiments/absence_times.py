"""Independent checks of the timed replies, including refusals and indexing costs."""

import csv
import hashlib
import sys
from collections import Counter
from functools import lru_cache

import numpy as np
import orjson
import zstandard as zstd

from src.absence import flags, measure
from src.absence_live import reply
from src.absence_policy import depth
from src.data import RESULTS

from .absence_data import entries
from .absence_gate import Panel, fees, loader
from .absence_grade import decisions
from .absence_offer import load
from .absence_service import COUNTS, config, family, parts, path, workload
from .common import write


class Reference:
    def __init__(self, mode, job, examples, take):
        self.mode = mode
        self.job = job
        self.choices = decisions(mode)
        self.examples = examples
        self.take = np.asarray(take)
        self.static = lru_cache(maxsize=24)(self.static)
        self.prices = lru_cache(maxsize=2)(self.prices)
        self.slice = lru_cache(maxsize=2)(self.slice)

    def static(self, label):
        d = self.choices[label]
        raw = load(self.mode, self.job, d.writer)
        return [reply(raw[i], self.examples[i].text, d) for i in self.take]

    def prices(self, head):
        p = Panel.read(self.mode, self.job, head)
        return loader(self.mode, head).cutoffs(p.x, p.y, p.both, p.length)

    def slice(self, head):
        from .absence_cap import slices

        p = Panel.read(self.mode, self.job, head)
        return slices(p, loader(self.mode, head), self.take)

    def expected(self, arm):
        name = family(arm)
        if name in self.choices:
            if self.job == "check" and name == "roberta":
                # No roberta data prepared for fitting rows. Grade output integrity directly.
                return None, None
            value = (
                0
                if self.mode == "closed" and name != "roberta" or name.startswith("basis_")
                else 1
                if name.startswith("early_")
                else 2
                if name.startswith("mid_")
                else 3
            )
            return self.static(name), np.full(len(self.take), value)
        if name.startswith("cap_"):
            from .absence_cap import evaluate, load

            _, head, rule, budget = name.split("_")
            allocation = load(self.mode, head)[rule, int(budget)]
            assigned, _ = evaluate(allocation, self.slice(head))
        else:
            head, rule, budget = name.split("_")
            price = fees(self.mode, head)[rule, int(budget)]
            assigned = depth(*self.prices(head)[rule], price)[self.take]
            if self.job == "test":
                with np.load(RESULTS / f"absence_{self.mode}_depths_{head}.npz") as f:
                    if not np.array_equal(assigned, f[rule + "_" + budget][self.take]):
                        raise ArithmeticError("Price replay drift")
        candidates = [self.static(k) for k in ("early_" + head, "mid_" + head, "many")]
        return [candidates[h - 1][i] for i, h in enumerate(assigned)], assigned


def read(job, phase, run, arm, n):
    raw = zstd.ZstdDecompressor().decompress(path(job, phase, run, arm).read_bytes())
    all_rows = []
    levels = []
    check = []
    for line, (a, b) in zip(raw.splitlines(), parts(n), strict=True):
        i, j, results, stage = orjson.loads(line)
        if (a, b) != (i, j) or b - a != len(results) or b - a != len(stage):
            raise ValueError("Block mismatch")
        check.append(hashlib.sha256(orjson.dumps(results)).hexdigest())
        all_rows.extend((p, tuple(tuple(pair) for pair in v)) for p, v in results)
        levels.extend(stage)
    return all_rows, np.asarray(levels), check


def quality(examples, answers):
    counts = np.zeros((len(answers), 4), "l")
    add = Counter(raw_given=0, locations=0, chars=0)
    for i, (x, (text, positions)) in enumerate(zip(examples, answers, strict=True)):
        if any(not 0 <= a < b <= len(x.text) for a, b in positions):
            raise ArithmeticError("Location outside sentence")
        if any(b > c for (a, b), (c, d) in zip(positions, positions[1:], strict=False)):
            raise ArithmeticError("Overlapping citations")
        if text != " ".join(x.text[a:b] for a, b in positions):
            raise ArithmeticError("Quotation mismatch")
        counts[i] = flags(x.answers, text)
        add.update(raw_given=int(bool(positions)), locations=len(positions), chars=len(text))
    return dict(**measure(*map(int, counts.sum(0)), len(examples)), **add), counts


def difference(a, b):
    if b is None:
        return -1
    return sum(i != j for i, j in zip(a, b, strict=True))


def contrast(rates, sample, numer, denom):
    return float((rates[numer] / rates[denom])), np.quantile(
        sample[numer] / sample[denom], [0.025, 0.975]
    )


def timings(services, words, base, models, paired, draws=5000, seed=852556):
    rng = np.random.default_rng(seed)
    chunks = [int(x["n"]) for x in services[0, base]]
    sets = sorted({k[0] for k in services})
    # Hold the singletons and last short block fixed. Resample the full-sized blocks together.
    weights = np.ones((draws, len(chunks)), dtype=int)
    full = np.flatnonzero(np.asarray(chunks) == 512)
    if len(full):
        weights[:, full] = rng.multinomial(len(full), np.ones(len(full)) / len(full), draws)
    samples = {}
    total = {}
    means = {}
    direct = []
    for arm in models:
        startup = float(np.mean([float(services[k, arm][0]["load_s"]) for k in sets]))
        per = np.array([[float(r["serve_s"]) for r in services[k, arm]] for k in sets])
        total[arm] = per.mean(0).sum() + startup
        samples[arm] = weights @ per.mean(0) + startup
        q = np.mean([words[k, arm]["f1"] for k in sets])
        m = np.mean([words[k, arm]["em"] for k in sets])
        means[arm] = dict(f1=q, em=m, serve_s=float(per.sum(1).mean()), load_s=startup)
        if not (
            arm.endswith(("_500", "_625", "_750", "_875"))
            or arm.startswith(("table_", "index_", "store_"))
        ):
            direct.append(arm)

    def enough(arm):
        return all(means[arm][k] + 0.01 >= means[base][k] for k in ("f1", "em"))

    cheap = min((a for a in direct if enough(a)), key=total.get)
    same = min((a for a in direct if all(paired[k, a] == 0 for k in sets)), key=total.get)
    outcome = []
    for arm in models:
        record = dict(
            arm=arm,
            n=sum(chunks),
            passes=len(sets),
            baseline=base,
            cheapest=cheap,
            identical=same,
            sufficient=int(enough(arm)),
            total_s=total[arm],
            **means[arm],
        )
        for reference, title in ((base, "reference"), (cheap, "fast"), (same, "strict")):
            ratio, (lo, hi) = contrast(total, samples, reference, arm)
            record.update({title: ratio, title + "_lo": lo, title + "_hi": hi})
        outcome.append(record)
    return outcome


def score(job, phase):
    mode, models = config(job)
    split = "check" if phase == "pilot" else "test"
    prefix = f"absence_{job}_{phase}"
    timing = {}
    with (RESULTS / f"{prefix}_service.csv").open() as f:
        for record in csv.DictReader(f):
            timing.setdefault((int(record["run"]), record["arm"]), []).append(record)
    ids, _, _ = workload(job, phase)
    raw = list(entries(mode, split))
    selected = [raw[i] for i in ids]
    ref = Reference(mode, split, raw, ids)
    base = "flow_many" if job == "closed" else "many"
    turns = (0,) if phase == "pilot" else (0, 1)
    summary = []
    marks = {}
    same = {}
    arrays = {}
    for run in turns:
        heavy, _, _ = read(job, phase, run, base, len(ids))
        for arm in models:
            block = timing[run, arm]
            answers, observed, digests = read(job, phase, run, arm, len(ids))
            if digests != [r["sha256"] for r in block]:
                raise ArithmeticError("Timer signature mismatch")
            expected, depths = ref.expected(arm)
            previous = read(job, phase, 0, arm, len(ids))[0] if run else answers
            q, score = quality(selected, answers)
            marks[run, arm] = q
            same[run, arm] = difference(answers, heavy)
            arrays[f"{run}_{arm}"] = np.column_stack([score, observed]).astype("B")
            counts = {
                field: sum(int(r[field]) for r in block)
                for field in (*COUNTS, "early", "mid", "full", "response_bytes")
            }
            summary.append(
                dict(
                    arm=arm,
                    run=run,
                    n=len(ids),
                    restore_s=block[0]["load_s"],
                    serve_s=block[-1]["cumulative_s"],
                    total_s=block[-1]["total_s"],
                    repeat_changes=difference(answers, previous),
                    quote_changes=difference(answers, expected),
                    price_changes=int((observed != depths).sum()) if depths is not None else -1,
                    changed_full=same[run, arm],
                    **q,
                    **counts,
                )
            )
    write(prefix + "_details", summary)
    np.savez_compressed(RESULTS / f"{prefix}_live.npz", **arrays)
    ratios = timings(timing, marks, base, models, same)
    write(prefix + "_times", ratios)
    for r in ratios:
        print(
            r["arm"],
            round(r["total_s"], 3),
            round(100 * r["f1"], 2),
            round(r["fast"], 3),
            flush=True,
        )


if __name__ == "__main__":
    score(*sys.argv[1:3])
