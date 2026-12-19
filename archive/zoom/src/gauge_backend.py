"""The unchanged 0.1.0 Apple ARM wheel. Require high/low interface parity."""

import hashlib
from pathlib import Path
import platform
import sys
import time

import colbandit as cb
from colbandit.core import _l2_normalize, _to_f32
import numpy as np

from .gauge import K,DEFAULT,N,answers
from .vertex_support import checked_ptr

WHEEL="65585c46122a8a0b0b6f9edd050d049fc6101fe7d94e704cab0133c820af3ba8"
CORE="39b016044fdac38c21db63711f03f3c1e2f1b4e6aa7be5e3c727873a87f058ce"
BINARY="8001b7e5fe1ffe011efaf418042a496ca3f2cfd1a01fa597a0ac1326d592c469"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def release():
    arch=platform.machine()
    if (
        arch!="arm64" or sys.platform!="darwin" or sys.version_info[:2]!=(3,12)
        or cb.__version__!="0.1.0" or digest(cb.core.__file__)!=CORE
        or digest(cb._kernel.__file__)!=BINARY
    ):
        raise RuntimeError("Check the pinned native release before running this comparison")
    return dict(machine=arch,release=cb.__version__,wheel=WHEEL,core=CORE,kernel=BINARY,
                python=platform.python_version(),numpy=np.__version__,threads=1)


class Program:
    def __init__(self,x,p):
        p=checked_ptr(p,len(x))
        if (
            x.ndim!=2 or x.shape[1] not in (96,112) or x.dtype not in (np.float16,np.float32)
            or np.max(np.diff(p))>300 or len(p)<K+6 or len(x)>=2**30
            or not np.isfinite(x).all()
        ):
            raise ValueError("Check document rows")
        start=time.perf_counter()
        self.model=cb.ColBandit()
        self.model.index([x[i:j] for i,j in zip(p[:-1],p[1:],strict=True)])
        self.seconds=time.perf_counter()-start
        m=self.model
        if (
            (m.alpha_ef,m.M,m.delta,m.n_threads,m.rng_seed,m.exact_rescore)!=(DEFAULT,5,0.01,1,42,True)
            or m.depth!=x.shape[1] or m.n_docs!=len(p)-1 or m._packed is None
            or not np.array_equal(m._offsets,p) or not np.isfinite(m._f32).all()
        ):
            raise ValueError("Changed public defaults")
        self.packed_bytes=sum(d.nbytes for d in m._packed)
        self.flat_bytes=sum(t.nbytes for t in (m._i8,m._f32,m._inv,m._offsets,m._sum_i8))
        self.n=m.n_docs

    def search(self,x,alpha):
        if (
            x.shape!=(N,self.model.depth) or x.dtype!=np.float32 or not x.flags.c_contiguous
            or not 0<=alpha<=1 or not np.isfinite(x).all()
        ):
            raise ValueError("Check query")
        start=time.perf_counter_ns()
        q=_l2_normalize(_to_f32(x))
        m=self.model
        if alpha==0:
            idx,y,stats=cb.full_maxsim(q,m._packed,K=K,n_threads=1)
        else:
            idx,y,stats=cb.colbandit_flat(
                q,m._i8,m._f32,m._inv,m._offsets,m._sum_i8,
                K=K,K_margin=5,alpha_ef=alpha,delta=0.01,n_threads=1,
                rng_seed=42,docs_packed=m._packed
            )
        seconds=(time.perf_counter_ns()-start)*1e-9
        ids,cost=answers(idx,y,self.n)
        coverage=stats.get("coverage",100.)/100.
        if not (0<=coverage<=1.00001) or (alpha and "coverage" not in stats):
            raise ArithmeticError("Missing or invalid execution counts")
        return ids,cost,dict(seconds=seconds,coverage=coverage,
            survivors=stats.get("survived",self.n),rounds=stats.get("warmup_rounds",1),
            fallback=stats.get("fallback_count",0))

    def verify(self,q,ids,score):
        x,y=self.model.search(q,k=K)
        np.testing.assert_array_equal(x,ids)
        np.testing.assert_array_equal(y,score)
