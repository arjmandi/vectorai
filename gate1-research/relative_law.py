"""Condition analytically on the terminal measurements inside each attention update."""

import torch
from relation_law import Flow


def condition(base, sites, log_obs):
    # log_obs[h,g,j,a] is the log likelihood of the signs in orientation h at site j.
    mass = base[sites]
    logits = mass.clamp_min(torch.finfo(mass.dtype).tiny).log().masked_fill(mass <= 0, -torch.inf)
    weighted = logits[None] + log_obs
    single = torch.logsumexp(weighted, dim=-1)
    weights = single.sum(-1).softmax(dim=0)
    posterior = (weighted.softmax(-1) * weights[:, :, None, None]).sum(dim=0)
    output = base.clone()
    output[sites] = posterior
    return output, weights


def evidence(scores):
    obs = scores[None] if scores.shape[1] == 1 else torch.stack((scores, -scores))
    return torch.nn.functional.logsigmoid(obs)


class Relative(Flow):
    def __init__(self, pkt, p, public, **kwargs):
        super().__init__(pkt, p, public, **kwargs)
        self.sites = torch.from_numpy(pkt["sites"])
        self.logs = evidence(torch.as_tensor(pkt["scores"], dtype=self.local.dtype))
        self.prefix = self.local
        self.local, self.orientation = condition(self.local, self.sites, self.logs)

    def target(self, q, **options):
        prior = super().target(q, **options)
        return condition(prior, self.sites, self.logs)[0]


def predictions(pkt, p, public, methods):
    with torch.inference_mode():
        field = Relative(pkt, p, public)
        for method in methods:
            field.calls = 0
            q = field.solve(method)
            assert (
                torch.isfinite(q).all()
                and q.min() >= -1.0e-6
                and (q.sum(1) - 1.0).abs().max() <= 1.0e-5
            )
            yield method, q.numpy(), field.calls
