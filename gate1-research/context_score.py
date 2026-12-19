"""Restore outside the training process, verify, then grade stories in original groups."""

import json
import resource
from types import SimpleNamespace

import numpy as np
from context_code import METHODS, encode, read, solve
from context_fit import PUBLIC, TRACES, model_path, signal
from factor_lab import ROOT, clock, heads, isolated
from first import bounds
from threadpoolctl import threadpool_limits

from budget import cap_for
from common import digest, save_csv, save_json, verify
from evaluate import SCORES, group_semantic, predict
from grade import SEED, get, weights
from hidden import trajectory_path
from innovation_fit import estimate_risk
from interpreter import decode
from machine import attributes, words
from modulation_score import control_methods
from static import assign
from stories import group_ids, parse, questions, text


def load(task, mode, method):
    file = model_path(task, mode, method)
    info = json.loads((TRACES / (file.stem + ".json")).read_text())
    with np.load(verify(file, info["sha256"])) as f:
        return dict(f)


def write(y, task, cap, method, head, w, purpose):
    start = clock()
    fields = attributes.infer(y, head)[0]
    slots = words.predict(y, w)
    candidates = []
    for mode in range(2):
        centers = np.load(PUBLIC / f"{task}-{mode}.npy").astype(float)
        idx = assign(signal(y, head, mode), centers)
        packet = encode(idx, len(centers), task, mode, method, int(purpose == "state"), cap)
        prior = load(task, mode, method)
        assert np.array_equal(prior["centers"], centers[:, :24])
        z = solve(packet, prior)
        candidates.append((estimate_risk(y, z, fields, head, w, slots, purpose), packet, z))
    loss, packet, z = min(candidates, key=lambda x: x[0])
    return packet, z, clock() - start


def grade(task, data, profile, method, y, head, truth, qs, stories, lines, w, r, **other):
    z = r["z"]
    facts = decode(z, head)
    outputs = predict(facts, qs)
    stats = group_semantic(z, y, stories, facts, truth, qs, outputs)
    key = profile + "_" + method
    data[key] = stats
    slots = r.get("slots")
    if slots is None:
        slots = words.predict(z, w)
    bad = np.flatnonzero([t != f for t, f in zip(truth, facts, strict=True)])
    failure = ""
    if len(bad):
        i = bad[0]
        failure = lines[i] + " -> " + str(facts[i])
    return dict(
        task=task,
        method=method,
        profile=profile,
        rrse=100 * np.sqrt(stats["error"].sum() / stats["energy"].sum()),
        strict=int(stats["verified"].sum()),
        answers=int(stats["correct"].sum()),
        facts=int(stats["fact_match"].sum()),
        n=len(y),
        clauses=int((words.codes(lines, w) == slots).all(1).sum()),
        failure=failure,
        **other,
    )


def test(task):
    head, w = heads()
    y = np.load(
        verify(
            trajectory_path(task, "test"),
            json.loads(open("results/states-test.json").read())[str(task)]["sha256"],
        )
    )
    cap = cap_for(task, 2)
    lines = text(task, "test")
    truth = [parse(s) for s in lines]
    qs = questions(task, "test")
    stories = group_ids(task, "test")
    data = {}
    scores = []
    extra = []
    details = {}

    def score(profile, method, r, **other):
        return grade(task, data, profile, method, y, head, truth, qs, stories, lines, w, r, **other)

    for method in METHODS:
        for profile in ["meaning", "state"]:
            packet, predicted, seconds = write(y, task, cap, method, head, w, profile)
            file = PUBLIC / f"test-{task}-{profile}-{method}.bin"
            file.write_bytes(packet)
            assert file.stat().st_size == cap
            _, mode, _, _, ids, k = read(packet)
            with isolated("context_code", model_path(task, mode, method)) as c:
                r = c.request(file.read_bytes())
            assert np.array_equal(predicted, r["z"])
            from context_code import width

            a = score(
                profile,
                method,
                r,
                mode=mode,
                k=k,
                cap=cap,
                stream=width(len(y), k),
                padding=cap - 32 - width(len(y), k),
                write_s=seconds,
                reader_s=float(r["read_s"]),
                solve_s=float(r["solve_s"]),
                reader_peak=int(r["reader_peak"]),
                writer_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sha256=digest(file),
            )
            scores.append(a)
            if method == "ode":
                model = load(task, mode, method)
                t = SimpleNamespace(facts=truth, slots=words.codes(lines, w))
                row = {}
                for radius in (0, 1, 2):
                    padded = np.pad(ids, (radius, radius), constant_values=-1)
                    context = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1)
                    row[str(radius)] = bounds(context, y, t)
                for variant in ("local", "global", "both", "reference"):
                    alt = solve(
                        packet,
                        model,
                        **({"steps": 0} if variant == "reference" else {"disable": variant}),
                    )
                    extra.append(score(profile, variant, dict(z=alt)))
                    row[variant] = dict(
                        relative=float(np.linalg.norm(alt - r["z"]) / np.linalg.norm(alt)),
                        facts_changed=int(
                            np.sum((attributes.infer(alt, head)[0] != r["fields"]).any(1))
                        ),
                        clauses_changed=int(np.sum((words.predict(alt, w) != r["slots"]).any(1))),
                    )
                details[profile] = row
            print(task, profile, method, a["strict"], round(a["rrse"], 3), flush=True)
    rivals = []
    for name in [*control_methods(task), "particle_direct"]:
        file = SCORES / f"task-{task}-{cap}-{name}.npz"
        data[name] = get(file)
        rivals.append(name)
    weights0 = weights(np.zeros(200), SEED + task)
    contrasts = []
    for metric in ("rrse", "strict", "answers"):

        def value(x, metric=metric):
            if metric == "rrse":
                return np.sqrt((weights0 @ x["error"]) / (weights0 @ x["energy"]))
            return (weights0 @ x["verified" if metric == "strict" else "correct"]) / (
                weights0 @ x["questions"]
            )

        v = {k: value(x) for k, x in data.items()}
        sign = -1 if metric == "rrse" else 1
        for profile in ("meaning", "state"):
            cand = v[profile + "_ode"]
            direct = [profile + "_" + m for m in METHODS if m != "ode"]
            for group, others in [
                ("all", rivals + [p + "_" + m for p in ("meaning", "state") for m in METHODS[:-1]]),
                ("matched", direct),
                ("initial", [direct[0]]),
            ]:
                st = np.stack([v[name] for name in others])
                idx = (sign * st).argmax(0)
                best = st[idx, np.arange(len(idx))]
                gain = 100 * sign * (cand - best)
                lo, hi, adjlo, adjhi = np.quantile(
                    gain[1:], [0.025, 0.975, 0.025 / 6, 1 - 0.025 / 6]
                )
                primary = group == "all" and profile == "meaning" and metric != "answers"
                contrasts.append(
                    dict(
                        task=task,
                        cap=cap,
                        metric=metric,
                        group=group,
                        profile=profile,
                        primary=int(primary),
                        rival=others[idx[0]],
                        candidate=100 * cand[0],
                        best=100 * best[0],
                        gain=gain[0],
                        lo=lo,
                        hi=hi,
                        adjusted_lo=adjlo if primary else "",
                        adjusted_hi=adjhi if primary else "",
                    )
                )
    details["groups"] = {
        k: {col: x[col].tolist() for col in ("verified", "questions", "correct", "error", "energy")}
        for k, x in data.items()
    }
    save_json(ROOT / f"context-{task}.json", details)
    return scores, extra, contrasts


def main():
    allrows = [[], [], []]
    with threadpool_limits(limits=1):
        for task in (9, 2, 5):
            for rows, new in zip(allrows, test(task), strict=True):
                rows.extend(new)
            for name, rows in zip(("scores", "audit", "comparisons"), allrows, strict=True):
                save_csv(ROOT / f"context-{name}.csv", rows)


if __name__ == "__main__":
    main()
