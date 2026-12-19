"""Couple attention to directed recurrence messages that exclude their own recipient."""

import torch
from repeat_law import links
from schedule_law import Schedule, strength


class Cavity(Schedule):
    """State is the stack of site and directed-edge probability rows."""

    def __init__(self, pkt, p, public, dtype=torch.float64, *, moving_query=False, policy="omit"):
        super().__init__(pkt, p, public, dtype, moving_query=moving_query)
        if policy not in ("omit", "hold", "ordinary", "external"):
            raise ValueError("Invalid edge condition")
        self.policy = policy
        dst, src, rev, *_ = links(pkt["g"])
        self.dst, self.src, self.rev = map(torch.from_numpy, (dst, src, rev))
        self.n = len(self.local)
        self.valid = torch.cat([self.valid, self.valid[self.src]], dim=0)
        self.local = torch.cat([self.local, self.local[self.src]], dim=0)
        self.base = self.rate * self.p0

    def terms(self, q):
        self.calls += 1
        self.smallest = min(self.smallest, float(q.min()))
        self.sum_error = max(self.sum_error, float((q.sum(-1) - 1.0).abs().max()))
        states, edges = q[: self.n], q[self.n :]
        x = self.states(states).unsqueeze(0)
        message = self.net(
            x if self.moving_query else self.guide, self.center.unsqueeze(0), x, self.graph
        )
        signal = torch.bmm(self.directions, message[0].unsqueeze(-1)).squeeze(-1)
        incoming = torch.zeros_like(self.base).index_add_(0, self.dst, edges)
        sites = self.like + (self.base + incoming).clamp_min(1.0e-30).log()
        others = incoming[self.src]
        if self.policy in ("omit", "hold"):
            others = (others - edges[self.rev]).clamp_min(0.0)
            if self.policy == "hold":
                others += self.local[self.dst]
        if self.policy == "external":
            others = torch.zeros_like(others)
        transmission = self.like[self.src] + (self.base[self.src] + others).clamp_min(1.0e-30).log()
        return torch.cat([sites, transmission]), torch.cat([signal, signal[self.src]])


def checked(q, model):
    low = min(model.smallest, float(q.min()))
    error = max(model.sum_error, float((q.sum(-1) - 1).abs().max()))
    if not torch.isfinite(q).all() or low < -1.0e-6 or error > 1.0e-5:
        raise ValueError("Outside simplex")
    return dict(calls=model.calls, minimum=low, sum_error=error, edges=len(model.src))


def infer(
    pkt, p, public, profile, mode, n, *, dtype=torch.float32, policy="omit", moving_query=False
):
    with torch.inference_mode():
        m = Cavity(pkt, p, public, dtype, policy=policy, moving_query=moving_query)
        if mode == "field":
            q = m.evolve(profile, n)
        elif mode == "frozen":
            q = m.frozen(profile, n)
        elif mode in ("time", "phase"):
            q = m.cascade(profile, n, mode)
        elif mode == "single":
            q = m.prob(m.terms(m.local), strength(profile, 0.5))
        elif mode == "stack":
            q = m.local
            for j in range(n):
                q = m.transfer(q, profile, (j + 0.5) / n)
        else:
            raise ValueError("Unknown reader")
        return q[: m.n].numpy(), checked(q, m)
