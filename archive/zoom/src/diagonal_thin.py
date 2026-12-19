"""A compact span head. Only the encoder retains its original square attention."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .diagonal import Conv, Strip, layers


def into_columns(x):
    """Output at (j,r) is input (j+r-w+1,w-1-r), in order of increasing starts."""
    n, w = x.shape
    if not 0 < w <= n:
        raise ValueError("Invalid stripe")
    p = F.pad(x.flip(1), (0, 0, w - 1, 0), value=-torch.inf).contiguous()
    return torch.as_strided(p, (n, w), (w, w + 1))


def reduce(x, values, by_end=False):
    """Apply the banded softmax to h-dimensional values."""
    n, w = x.shape
    if by_end:
        x = into_columns(x)
        v = F.pad(values, (0, 0, w - 1, 0))
    else:
        v = F.pad(values, (0, 0, 0, w - 1))
    window = v.unfold(0, w, 1).transpose(1, 2)
    return torch.bmm(x.softmax(1).view(n, 1, w), window).squeeze(1)


def decode(x, threshold, n):
    """Mutual row/column normalized maxima with the release's first-index tie rule."""
    if x.ndim != 2 or x.shape[0] != n or not 1 <= x.shape[1] <= n:
        raise ValueError("Incompatible band")
    a = x.softmax(1).argmax(1)
    b = into_columns(x).softmax(1).argmax(1)
    i = torch.arange(n)
    j = i + a
    if torch.any(j >= n):
        raise ArithmeticError("Invalid winning address")
    match = (j - x.shape[1] + 1 + b[j] == i) & (x[i, a] > threshold)
    return torch.stack((i[match], j[match]), 1).tolist()


def square(x):
    """Diagnostic helper only. Reconstruct the valid positions with a hard outer mask."""
    n, w = x.shape
    i, d = (torch.arange(n)[:, None] + torch.arange(w) < n).nonzero(as_tuple=True)
    y = x.new_full((n, n), -torch.inf)
    y[i, i + d] = x[i, d]
    return y


class Thin(Strip):
    def scores(self, valid):
        out = valid.new_full((self.n, self.w), -torch.inf)
        out[self.addresses] = valid.view(-1)
        return out


class Window(Conv):
    """A direct 25-tap dot product with read-only views of the slanted windows."""

    def __init__(self, layer, gap):
        super().__init__(layer, gap, "gather")

    def gathered(self, band, inputs):
        x = inputs.contiguous()
        w, h = band.width, x.shape[-1]
        step = w * h
        patch = torch.as_strided(
            x[:, 4:],
            (band.n, band.w, 5, 5, h),
            (step, h, step - h, h, 1),
        )
        # Stay inside a small slice of the virtual im2col matrix. End rows may contain
        # a few redundant outputs, but each output uses standard dense linear algebra.
        batch = max(1, 512 // band.w)
        y = torch.cat(
            [F.linear(a.reshape(-1, 25 * h), self.table, self.base) for a in patch.split(batch)]
        )
        return y.view(band.n, band.w, -1)[band.addresses]


def compose(*ops):
    """Compose the affine maps in the given order, applying the leftmost first."""
    if not ops:
        raise ValueError("At least one affine map is needed")
    last = ops[-1]
    a, b = last.weight.double(), last.bias.double()
    for op in ops[-2::-1]:
        b = b + a @ op.bias.double()
        a = a @ op.weight.double()
    return a, b


class Project:
    """The first boundary ReLU is the last operation before three small linear maps."""

    def __init__(self, first, left, right, value, final):
        self.hidden = first.linear1
        self.activation = first.activate
        seq = [
            compose(first.linear2, left),
            compose(first.linear2, right),
            compose(first.linear2, value, final),
        ]
        self.width = [len(b) for _, b in seq]
        self.params = tuple(torch.cat(t).to(first.linear1.weight) for t in zip(*seq, strict=True))

    def __call__(self, x):
        y = self.activation(self.hidden(x))
        return F.linear(y, *self.params).split(self.width, dim=1)


class Compact:
    """Project values before attention. Store row and column scores in start/length form."""

    def __init__(self, model, gap, method):
        self.model = model
        self.gap = gap
        rep = model.boundary_representation
        agg = rep.boundary_aggregation
        parts = layers(model)
        maps = [part[0].s_mapping for part in parts]
        self.left = Project(rep.boundary_enum.s_boundary_enum, *maps[:2], agg.W2_s, maps[2])
        self.right = Project(rep.boundary_enum.e_boundary_enum, *maps[:2], agg.W2_e, maps[2])
        self.stages = []
        for obj, conv, score in parts:
            enum = SimpleNamespace(
                layer_norm=obj.layer_norm,
                pos_embedding=obj.pos_embedding,
                s_mapping=torch.nn.Identity(),
            )
            p = (enum, conv, score)
            self.stages.append(Window(p, gap) if method == "window" else Conv(p, gap, method))

    def __call__(self, cls, ctx, size):
        n = len(ctx)
        band = Thin(n, size, self.gap)
        z = F.pad(ctx, (0, 0, 0, size - n))
        a, b, v = self.left(z)
        c, d, u = self.right(z)
        s = self.stages[0](band, a, c)
        t = self.stages[1](band, b, d)
        lo = reduce(s, v[:n])
        hi = reduce(t, u[:n], by_end=True)
        pad = (0, 0, 0, size - n)
        val = self.stages[2](band, F.pad(lo, pad), F.pad(hi, pad), last=True)
        cutoff = self.model.span_scoring.mlp_cls(cls[None]).reshape(())
        if not cutoff.isfinite() or cutoff <= -5000:
            raise ArithmeticError("Untrusted cutoff")
        return s, t, val, cutoff
