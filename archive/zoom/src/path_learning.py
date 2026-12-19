"""Learn hidden passage segments from unordered support sets. Torch is a training dependency.

A positive prior gives the cost of starting a segment at each passage. The response
matrix describes one observed ordering of query channels. All nonempty segmentation
boundaries and all passage assignments, including repeats, enter the denominator.
The training numerator counts each of the target addresses once, in any order.
"""

from functools import lru_cache

import torch
from torch import nn
from torch.nn.functional import pad


@lru_cache(maxsize=32)
def subsets(k):
    """Subset transitions with sorted parent and last item, independent of targets."""
    if k < 1 or k > 8:
        raise ValueError("Check count")
    result = []
    prev = [0]
    for h in range(1, k + 1):
        curr = [m for m in range(1, 1 << k) if m.bit_count() == h]
        actions = [(prev.index(m ^ (1 << i)), i) for m in curr for i in range(k) if m & (1 << i)]
        result.append((curr, [a for a, _ in actions], [b for _, b in actions]))
        prev = curr
    return result


def segment_tables(prior, response, gold=None):
    """All possible intervals summed over sources. Materialize individual ones only for gold."""
    prefix = pad(response.cumsum(-1), (1, 0))
    left = (-prefix).exp() * prior[:, :, None]
    right = prefix.exp()
    all_paths = (left.transpose(1, 2) @ right).triu(diagonal=1)
    if gold is None:
        return all_paths
    # Gold rows use only the first h addresses. Unused slots need never carry a label.
    i = torch.arange(len(prior), device=gold.device)[:, None]
    used = left[i, gold].unsqueeze(-1)
    selected = (used * right[i, gold].unsqueeze(-2)).triu(diagonal=1)
    return all_paths, selected


def totals(table, k):
    """Conditional partition functions for exactly 1,...,k nonempty segments."""
    v = table[:, 0, :]
    rows = [v[:, -1]]
    for _ in range(1, k):
        v = torch.bmm(v[:, None, :], table).squeeze(1)
        rows.append(v[:, -1])
    return torch.stack(rows, dim=1)


def labeled(table):
    """Weight for the first h labels, once each, in any permutation."""
    batch, k, t, _ = table.shape
    v = table.new_zeros((batch, 1, t))
    v[:, :, 0] = 1
    rows = []
    for h, (states, parents, last) in enumerate(subsets(k), 1):
        observed = v[:, parents, :].unsqueeze(-2) @ table[:, last, :, :]
        v = observed.reshape(batch, len(states), h, t).sum(dim=2)
        assert states[0] == (1 << h) - 1
        rows.append(v[:, 0, -1])
    return torch.stack(rows, dim=1)


def loss(prior, response, gold, count):
    """Mean negative conditional log-probability per required address.

    Float64 at the dynamic program permits a very unlikely training path and gaps
    of many orders of magnitude without clipping the target probability.
    """
    t, u = segment_tables(prior.double(), response.double(), gold)
    idx = (torch.arange(len(count), device=count.device), count - 1)
    normal = totals(t, gold.shape[1])[idx]
    positive = labeled(u)[idx]
    return (normal.log() - positive.log()) / count


def shares(prior, response, k):
    """At each count give every segment an equal share of its path's probability.

    The derivative acts on *unnormalized* start weights. It counts occurrences
    of an address even when that address explains two non-adjacent pieces.
    """
    with torch.enable_grad():
        p = prior.detach().double().requires_grad_()
        table = segment_tables(p, response.detach().double())
        norms = totals(table, k)
        out = []
        for i in range(k):
            grad = torch.autograd.grad(norms[:, i].log().sum(), p, retain_graph=i < k - 1)[0]
            out.append((p.detach() * grad) / (i + 1))
    return torch.stack(out, 1), norms.detach()


class Network(nn.Module):
    """Same local weights, activations and parameter count for all neural comparisons."""

    def __init__(self, width, kind):
        super().__init__()
        if kind not in ("path", "disorder", "direct", "pool"):
            raise ValueError("Unknown observation rule")
        self.kind = kind
        self.local = nn.Sequential(
            nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 12), nn.SiLU(), nn.Linear(12, 1)
        )
        self.start = nn.Linear(4, 1)
        self.step = nn.Linear(4, 1, bias=False)
        self.boost = nn.Linear(4, 1, bias=False)
        self.steep = nn.Parameter(torch.tensor([0.2]))
        with torch.no_grad():
            self.step.weight.copy_(torch.tensor([[0.016, 0.038, 0.019, 0.012]]))
            self.boost.weight.copy_(torch.tensor([[0.04, 0.05, 0.02, 0.04]]))
            self.start.weight.copy_(torch.tensor([[0.1, 0.2, 0.1, 0.1]]))
            self.start.bias.zero_()

    def forward(self, local, channels, order=None):
        z = self.local(local).squeeze(-1)
        x = channels.to(z.dtype) * 0.1
        t = self.start(x).squeeze(-1)
        shift = self.step(x).squeeze(-1) + self.steep * self.boost(x).squeeze(-1).relu()
        response = 1.25 * torch.tanh(shift / 1.25)
        z = z + 0.12 * t.sum(-1)
        if self.kind == "direct":
            # A single all-query score, regardless of latent count.
            z = z + response.sum(-1)
            response = torch.zeros_like(response)
        elif self.kind == "pool":
            response = response.mean(-1, keepdim=True).expand_as(response)
        elif self.kind == "disorder":
            if order is None:
                raise ValueError("Expected a query-specific channel permutation")
            response = torch.gather(response, -1, order[:, None, :].expand_as(response))
        return torch.softmax(18 * torch.tanh(z / 18), dim=-1), response


def direct_loss(prior, gold, count):
    used = torch.arange(gold.shape[1], device=gold.device)[None, :] < count[:, None]
    return (-torch.gather(prior, 1, gold).log() * used).sum(1) / count - torch.lgamma(
        count + 1.0
    ) / count
