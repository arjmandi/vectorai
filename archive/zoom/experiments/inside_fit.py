"""Train only on the teacher responses assigned to tune. No access to check or final questions."""

import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from src.data import OUT
from src.inside_head import HEADS, STEPS, Forecast, loss

from .common import write
from .inside_data import FOLDER, LAYERS, Data

SAVE = OUT / "inside"


def file(k, name, epoch, pilot=False):
    return (FOLDER / "pilot" if pilot else SAVE) / f"future-{k}-{name}-{epoch}.safetensors"


def model(k, name, epoch, pilot=False):
    m = Forecast(name)
    m.load_state_dict(load_file(file(k, name, epoch, pilot)))
    return m.eval()


class Reader:
    def __init__(self, data, k):
        self.data = data
        self.states = data.layer(k)
        self.order = np.argsort(data.size, kind="stable")

    def blocks(self, g=None, size=128):
        order = (
            self.order
            if g is None
            else np.argsort(self.data.size * g.uniform(0.92, 1.08, self.data.n))
        )
        blocks = [order[i : i + size] for i in range(0, len(order), size)]
        if g is not None:
            g.shuffle(blocks)
        for ix in blocks:
            n = self.data.size[ix]
            valid = np.arange(n.max())[None, :] < n[:, None]
            index = self.data.ptr[ix, None] + np.where(valid, np.arange(n.max())[None, :], 0)
            x = torch.from_numpy(self.states[index]).float()
            prior = torch.from_numpy(self.data.prior[index])
            future = torch.from_numpy(self.data.label[index])
            yield ix, index, torch.from_numpy(valid), x, prior, future


def train(key, name, k, reader, snapshots):
    pilot = key == "pilot"
    torch.manual_seed(8631)
    rng = np.random.default_rng(8644)
    state = Forecast(name)
    optimizer = torch.optim.AdamW(state.parameters(), lr=0.004, weight_decay=0.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, max(snapshots), eta_min=0.00027
    )
    logs = []
    start = time.perf_counter()
    for epoch in range(1, max(snapshots) + 1):
        weighted = 0.0
        for ix, _, mask, x, prior, future in reader.blocks(rng):
            optimizer.zero_grad(set_to_none=True)
            out = state(x, prior)
            error = loss(out, future, mask[:, 1:], name)
            error.backward()
            torch.nn.utils.clip_grad_norm_(state.parameters(), 3.0, error_if_nonfinite=True)
            optimizer.step()
            weighted += len(ix) * float(error.detach())
        schedule.step()
        elapsed = time.perf_counter() - start
        active = epoch in snapshots
        saved = 0
        if active:
            path = file(k, name, epoch, pilot)
            save_file(state.state_dict(), path)
            saved = path.stat().st_size
            replica = model(k, name, epoch, pilot)
            with torch.no_grad():
                torch.testing.assert_close(state(x, prior), replica(x, prior), rtol=0.0, atol=0.0)
        row = dict(
            layer=k,
            kind=name,
            epoch=epoch,
            loss=weighted / reader.data.n,
            pairs=reader.data.n,
            seconds=elapsed,
            parameters=sum(a.numel() for a in state.parameters()),
            learned=sum(a.numel() for a in state.parameters() if a.requires_grad),
            first=float(state.coefficient[0].detach()),
            last=float(state.coefficient[1].detach()),
            snapshot=active,
            bytes=saved,
        )
        if active or epoch == 1:
            print(key, k, name, epoch, round(row["loss"], 4), round(elapsed, 2), flush=True)
        logs.append(row)
    return logs


def fit(key):
    if key not in ("pilot", "tune"):
        raise ValueError("This partition is excluded from fitting")
    data = Data(key)
    pilot = key == "pilot"
    SAVE.mkdir(parents=True, exist_ok=True)
    records = []
    for k in LAYERS if not pilot else [6]:
        reader = Reader(data, k)
        for name in HEADS:
            records.extend(train(key, name, k, reader, (1, 2) if pilot else STEPS))
            write("inside_fit_" + key, records)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for job in sys.argv[1:]:
        fit(job)
