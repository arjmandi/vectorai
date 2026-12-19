"""Fit one shared conditional lexical prior to separate news. No task labels or solver."""

import json
import resource
from time import perf_counter as clock

import numpy as np
import torch
from drop_planes import inputs
from relation_attention import WIDTH, Context, features, geometry, network
from relation_news import corpus
from surface_fit import CACHE, ROOT
from surface_public import FIRST, LAST
from torch.nn.functional import cross_entropy

from common import digest, save_json, verify

BANK = CACHE / "relation-attention.npz"
PIN = ROOT / "relation-attention.json"
SEED = 910753
FIT = 229376
N = 128
BATCH = 8
EPOCHS = 10


def loaded():
    with np.load(verify(BANK, json.loads(PIN.read_text())["sha256"]), allow_pickle=False) as t:
        return dict(t)


def basis(d):
    z = d[FIRST:LAST]
    mean = z.mean(0, dtype="f8").astype("f4")
    x = z - mean
    val, vec = np.linalg.eigh((x.T @ x).astype(float) / len(x))
    j = np.arange(len(val) - 1, len(val) - 1 - WIDTH, -1)
    return dict(axes=(vec[:, j] / np.maximum(np.sqrt(val[j]), 1.0e-6)).astype("f4"), origin=mean)


def label_map(groups):
    v = np.full(LAST, -1, int)
    site = np.full(LAST, -1, int)
    i, j = np.where(groups > 0)
    v[groups[i, j]] = i
    site[groups[i, j]] = j
    assert v[FIRST:].min() >= 0 and np.all(site[FIRST:] >= 0)
    return torch.from_numpy(v), torch.from_numpy(site)


def train(p, d, ids):
    start = clock()
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    bank = basis(d)
    f = features(d, bank)
    g, label = label_map(p["groups"])
    groups = torch.as_tensor(p["groups"].astype(int))
    valid = groups > 0
    counts = np.bincount(ids[:FIT], minlength=len(d))
    prior = np.log(0.5 + counts[p["groups"]]).astype("f4")
    bank["news_prior"] = prior
    base = torch.from_numpy(prior).masked_fill(~valid, -torch.inf)
    num = valid.sum(1)
    means = f[groups].sum(1) / num[:, None]
    setup = geometry(N)
    cal = torch.as_tensor(ids[FIT:].astype(int)).view(-1, N)
    pool = torch.as_tensor(ids[:FIT].astype(int)).view(-1, N)
    net = Context()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00015)

    def batch(x, training):
        region = g[x]
        c = means[region]
        idx = groups[region]
        candidates = f[idx]
        target = label[x]
        # Independent proposals remove the self label from the query during training.
        if training:
            r = torch.rand(x.shape + (2,))
            random_slots = (r * num[region][:, :, None]).long()
            draws = f[idx.gather(2, random_slots)]
            guide = 0.5 * (c + draws[:, :, 0])
            mix = (torch.rand_like(x, dtype=torch.float32) < 0.15).unsqueeze(2)
            neighbors = torch.where(mix, draws[:, :, 1], f[x])
        else:
            guide = c
            neighbors = f[x]
        correction = net(guide, c, neighbors, setup)
        logits = base[region] + torch.einsum("bnd,bnkd->bnk", correction, candidates)
        loss = cross_entropy(logits.flatten(0, 1), target.flatten())
        return loss, logits, target

    best = float("inf")
    trace = []
    local = base[g[cal]]
    y = label[cal]
    plain = dict(
        nll=float(cross_entropy(local.flatten(0, 1), y.flatten())),
        correct=int((local.argmax(2) == y).sum()),
    )
    for epoch in range(EPOCHS + 1):
        net.train()
        if epoch:
            for index in torch.randperm(len(pool)).split(BATCH):
                loss, _, _ = batch(pool[index], True)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            schedule.step()
        net.eval()
        nll = 0.0
        correct = 0
        with torch.no_grad():
            for x in cal.split(BATCH):
                loss, logits, y = batch(x, False)
                nll += float(loss) * x.numel()
                correct += int((logits.argmax(2) == y).sum())
        nll /= cal.numel()
        trace.append(dict(epoch=epoch, nll=nll, correct=correct, seconds=clock() - start))
        if nll < best:
            chosen = epoch
            best = nll
            state = {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}
        print(epoch, round(nll, 5), correct, round(clock() - start, 1), flush=True)
    bank.update(state)
    ref = network(bank)
    net.load_state_dict(ref.state_dict())
    with torch.no_grad():
        x = cal[:1]
        q = means[g[x]]
        test = net(q, q, f[x], setup)
    np.savez(BANK, **bank)
    with np.load(BANK, allow_pickle=False) as data:
        restored = network(data)
        test2 = restored(q, q, features(d, data)[x], setup)
    torch.testing.assert_close(test, test2, rtol=0.0, atol=0.0)
    meta = dict(
        seed=SEED,
        train=FIT,
        cal=len(ids) - FIT,
        window=N,
        epochs=EPOCHS,
        batch=BATCH,
        parameters=sum(w.numel() for w in net.parameters()),
        chosen=chosen,
        prior=plain,
        history=trace,
        bytes=BANK.stat().st_size,
        sha256=digest(BANK),
        elapsed_s=clock() - start,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_json(PIN, meta)


if __name__ == "__main__":
    tok, p, d = inputs()
    train(p, d, corpus(tok))
