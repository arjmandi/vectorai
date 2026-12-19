"""Changes of coordinates that leave the ideal ranking invariant."""

from dataclasses import dataclass

import numpy as np

from .data import CACHE
from .vertex_data import D,N

HOME=CACHE/"gauge"
BASIS=("raw","unit","zero","one","five","six","sixteen")
PINS={"one":1,"five":5,"six":6,"sixteen":16}
DEFAULT=0.2
EXTRAS=(0.05,0.10,0.40,1.00)
WIDTH=16
ANCHOR=3/8
RADIUS2=6*ANCHOR**2
SIZES=(32,64,128,256,512)
K=8
NAMES=("direct","archive","word",*(f"prefix{x}" for x in SIZES))


def unit(x):
    if (x.ndim<2 or x.shape[-1]!=D or not x.size or x.dtype not in (np.float16,np.float32)):
        raise ValueError("Check floating array")
    f=np.ascontiguousarray(x,dtype="f")
    size=np.linalg.norm(f,axis=-1,keepdims=True)
    if not np.all((size>1e-8)&np.isfinite(size)):
        raise ValueError("Expected finite nonzero rows")
    return f/size


def anchor(name):
    if name not in BASIS:
        raise ValueError("Unknown basis")
    if name in ("unit","raw"):
        return np.empty(0,"f")
    v=np.zeros(WIDTH,"f")
    if name in PINS:
        n=PINS[name]
        v[:n]=np.sqrt(RADIUS2/n)
    return v


def extend(name,raw,normalized):
    if (
        name not in BASIS or raw.shape!=normalized.shape or raw.shape[-1]!=D
        or normalized.dtype!=np.float32
    ):
        raise ValueError("Check extension inputs")
    if name=="raw":
        return raw
    if name=="unit":
        return normalized
    h=anchor(name)
    out=np.empty((*raw.shape[:-1],D+WIDTH),"f")
    out[...,:D]=normalized
    out[...,D:]=h
    return out


def characteristics(x):
    if x.ndim<2 or x.shape[-1]!=D or x.dtype!=np.float32:
        raise ValueError("Check basis")
    z=x.reshape(-1,D)
    mean=z.mean(0,dtype=np.float64)
    hist=np.zeros(D+1,np.int64)
    maximum=0.
    for j in range(0,len(z),16384):
        t=np.abs(z[j:j+16384])
        maximum=max(maximum,float(t.max()))
        hist+=np.bincount((t>ANCHOR).sum(-1),minlength=D+1)
    if hist.sum()!=len(z):
        raise ArithmeticError("Incomplete scale counts")
    return dict(n=len(z),center=float(np.linalg.norm(mean)),largest=maximum,
                above=int(hist[1:].sum()),changed=int(hist[6:].sum()))


@dataclass(frozen=True)
class Mode:
    basis:str
    alpha:float

    @property
    def key(self):
        if self.alpha==0:
            return self.basis+"_packed"
        return self.basis+f"_cb{round(100*self.alpha):02d}"

    @property
    def distance_scale(self):
        return 1+RADIUS2 if self.basis in PINS else 1.


def modes(name):
    if name not in BASIS:
        raise ValueError("Unknown comparison")
    extra=EXTRAS if name in ("raw","six") else ()
    return tuple(Mode(name,a) for a in (0.,DEFAULT,*extra))


CONFIGS=tuple(c for name in BASIS for c in modes(name))
KEYS=(*NAMES,*(c.key for c in CONFIGS))


def answers(ids,score,n):
    g=np.asarray(ids,dtype=int)
    d=np.asarray(score,dtype=float)
    if (
        g.shape!=(K,) or len(set(g))!=K or g.min()<0 or g.max()>=n
        or d.shape!=(K,) or not np.isfinite(d).all() or np.any(np.diff(d)<0)
        or np.any((d< -1.0e-6)|(d>2*N+1.0e-6))
    ):
        raise ValueError("Invalid retrieval results")
    return g.astype("<u2"),d


def select(y,m=K):
    if y.ndim!=1 or not K<=m<=len(y)<=65535 or not np.isfinite(y).all():
        raise ValueError("Check full scores")
    return np.argsort(-y,kind="stable")[:m].astype("i")


def prefix(early,ref):
    if ref.shape!=early.shape:
        raise ValueError("Mismatched scores")
    order=select(early,max(SIZES))
    labels={"word":order[:K]}
    for m in SIZES:
        idx=order[:m]
        labels[f"prefix{m}"]=idx[np.lexsort((idx,-ref[idx]))[:K]]
    return labels
