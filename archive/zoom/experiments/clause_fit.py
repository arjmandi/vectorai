"""Train the shared readers on ContractNLI. No test access during training."""

import csv
import json
import os
import sys
import time

import numpy as np
import torch
from safetensors.torch import save_file

from src.clause_data import CACHE, RESULTS, Library, batches, read
from src.clause_metric import evaluate, initial
from src.clause_net import Shared, objective, predict, targets


def plan(lib, rng):
    seq = batches(lib.project(rng=rng), rng=rng)
    updates = []
    n = 0
    for b in seq:
        if not updates or n >= 1650:
            updates.append([])
            n = 0
        updates[-1].append(b)
        n += sum(map(len, b))
    return updates


def fit(smoke=False):
    run = "dry" if smoke else "shared"
    seed = 617
    torch.set_num_threads(int(os.environ.get("CLAUSE_THREADS", "2")))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    train, dev = read("train"), read("dev")
    truth = targets(train, train.marks())
    gold = dev.marks()
    training = Library(train)
    test = batches(Library(dev).project())
    net = Shared()
    epochs = [plan(training, rng) for _ in range(10)]
    if smoke:
        epochs = [epochs[0][:6]]
    N = sum(map(len, epochs))
    rates = [4e-5, 0.001]
    opt = torch.optim.AdamW(
        [
            {"params": net.net.parameters()},
            {"params": [*net.first.parameters(), *net.second.parameters()]},
        ],
        lr=rates[0],
        weight_decay=0.01,
        foreach=False,
    )
    print(
        "prepared",
        N,
        sum(p.numel() for p in net.parameters()),
        round(time.perf_counter() - t0, 3),
        flush=True,
    )
    record = {"mean": -np.inf, "map": -np.inf}
    steps = 0
    choice = {}
    dest = (CACHE if smoke else RESULTS) / f"clause_{run}.csv"
    for ep, groups in enumerate(epochs, 1):
        net.train()
        seen = 0
        length = 0
        work = 0
        total = 0.0
        start = time.perf_counter()
        for i, g in enumerate(groups, 1):
            steps += 1
            r = min(steps / (N * 0.1), max(0.05, (N - steps) / (0.9 * N)))
            for group, rate in zip(opt.param_groups, rates, strict=True):
                group["lr"] = rate * r
            opt.zero_grad(set_to_none=True)
            count = sum(len(x.spans) for b in g for x in b)
            for batch in g:
                loss = objective(net(batch), truth) / count
                total += float(loss.detach()) * count
                loss.backward()
                length += sum(map(len, batch))
                work += max(map(len, batch)) * len(batch)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            seen += count
            if i in (1, 5, 10) or i % 25 == 0:
                print(
                    run,
                    ep,
                    i,
                    len(groups),
                    seen,
                    length,
                    round(total / seen, 4),
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )
        mid = time.perf_counter()
        if not smoke:
            assert seen == train.ptr[-1]
        scores = predict(net, test, dev.ptr[-1])
        end = time.perf_counter()
        for layer, x in zip((6, 12), scores, strict=True):
            metrics = evaluate(dev, gold, *initial(dev, x))
            row = dict(
                model=run,
                seed=seed,
                epoch=ep,
                depth=layer,
                seen=seen,
                tokens=length,
                padded=work,
                loss=total / seen,
                train_s=mid - start,
                dev_s=end - mid,
                parameters=sum(p.numel() for p in net.parameters()),
                **metrics,
            )
            first = ep == 1 and layer == 6
            with open(dest, "w" if first else "a") as f:
                w = csv.DictWriter(f, fieldnames=row)
                if first:
                    w.writeheader()
                w.writerow(row)
            print(
                run,
                ep,
                layer,
                *(round(metrics[k], 5) for k in ("mean", "acc", "c", "e", "map", "p80")),
                round(end - start, 1),
                flush=True,
            )
            if not smoke and layer == 12:
                for key in record:
                    if metrics[key] > record[key]:
                        record[key] = metrics[key]
                        choice[key] = ep
                        save_file(
                            net.state_dict(),
                            CACHE / f"{run}-{key}.safetensors",
                            metadata={"epoch": str(ep)},
                        )
        if not smoke:
            (CACHE / f"{run}-epochs.json").write_text(json.dumps(choice, sort_keys=True))
    print("finish", run, choice, round(time.perf_counter() - t0, 2), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] not in (["smoke"], ["fit"]):
        raise SystemExit("use smoke or fit")
    fit(sys.argv[1] == "smoke")
