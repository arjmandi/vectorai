"""A matched comparison of ranked addresses, their evidence and where misses arose."""

import numpy as np

from .gauge import K,KEYS,NAMES
from .last_grade import complete
from .shelves_grade import resamples,titles
from .vertex_score import indices

STAGES=("packed","cb20")
PRIMARY=tuple(
    ("six_"+stage,base+"_"+stage,metric)
    for stage in STAGES for base in ("raw","five","sixteen") for metric in ("overlap","complete8")
)
# Separate simultaneous intervals for the requested 95%/one-point performance levels.
TARGETS=tuple(
    ("six_"+stage,comp,metric)
    for stage in STAGES for comp,metric in (("", "overlap"),("direct","complete8"))
)
SEED={"title":46128,"question":46129}
DRAWS=20000


def hit(a,b):
    if a.ndim!=2 or b.shape!=a.shape or a.dtype.kind not in "ui" or b.dtype.kind not in "ui":
        raise ValueError("Check input rankings")
    return (a[:,:,None]==b[:,None,:]).any(axis=2)


def flow(direct,packed,chosen):
    """For each direct top-K entry, record whether packing or pruning lost it."""
    if direct.shape[1]!=K:
        raise ValueError("Wrong result size")
    for x in (direct,packed,chosen):
        if not len(x) or np.any(np.diff(np.sort(x.astype(np.int64),axis=1),axis=1)<=0):
            raise ValueError("Repeated or missing addresses")
    before=hit(direct,packed)
    after=hit(direct,chosen)
    together=(before & after).sum(1)
    missed=(~before & ~after).sum(1)
    hurt=(before & ~after).sum(1)
    recovered=(~before & after).sum(1)
    if np.any(together+missed+hurt+recovered!=K):
        raise ArithmeticError("Inconsistent transition")
    return dict(
        first_same=chosen[:,0]==direct[:,0],
        exact=(chosen==direct).all(1),
        same_set=after.all(1),
        overlap=after.mean(1),
        packed_overlap=hit(packed,chosen).mean(1),
        packed_exact=(chosen==packed).all(1),
        missed=missed,
        dropped=hurt,
        rescued=recovered,
        common=together,
    )


def evaluate(rank,meta):
    if (
        rank.shape!=(meta.n,len(KEYS),K) or rank.dtype!=np.uint16
        or rank.max()>=len(meta.lengths) or np.any(meta.needed<=0)
    ):
        raise ValueError("Check gradeable addresses")
    d=dict(zip(KEYS,np.moveaxis(rank,1,0),strict=True))
    base=d["direct"]
    ref=complete(base,meta)[:,0]
    panel={}
    for k,r in d.items():
        packed=d[k.split("_")[0]+"_packed"] if k not in NAMES else base
        info=flow(base,packed,r)
        score=complete(r,meta)
        panel[k]=dict(
            **info,
            first=complete(r[:,:1],meta)[:,1],
            any3=complete(r[:,:3],meta)[:,1],
            complete8=score[:,0],any8=score[:,1],words=score[:,2],
            gained=score[:,0]>ref,lost=score[:,0]<ref,
        )
        same=info["same_set"]
        if np.any(score[same,0]!=ref[same]):
            raise ValueError("Same addresses got different scores")
    return panel


def summarize(books,hops,panel):
    if books.shape!=hops.shape or books.ndim!=1 or not len(hops):
        raise ValueError("Check grouped requests")
    rows=[]
    all_=np.ones(len(books),bool)
    masks={"all":all_, "four":hops==4, "through_three":hops<=3,
           "without_second":books!=37,"first_edition":books==35,"second_edition":books==37}
    for subset,mask in masks.items():
        if not mask.any():
            continue
        idx,sizes=indices(books,mask)
        for key,row in panel.items():
            f=np.column_stack(list(row.values()))[idx].astype(float)
            z=titles(f,sizes)
            totals=f.sum(0)
            mean=f.mean(0)
            balanced=z.mean(0)
            stat=dict(zip(row,mean,strict=True))
            for fields,values,prefix in (
                (("first","any3","complete8","exact","same_set","gained","lost","dropped","rescued",
                  "missed","common"),totals,"n_"),
                (("overlap","complete8","exact","first","any3","words"),balanced,"work_"),
            ):
                pos=dict(zip(row,values,strict=True))
                for field in fields:
                    stat[prefix+field]=int(pos[field]) if prefix=="n_" else pos[field]
            if stat["n_missed"]+stat["n_common"]+stat["n_rescued"]+stat["n_dropped"]!=len(f)*K:
                raise ArithmeticError("Invalid address conservation")
            rows.append(dict(subset=subset,method=key,n=len(f),works=len(sizes),**stat))
    return rows


def intervals(books,panel,unit,draws=DRAWS):
    if unit not in SEED or draws<1:
        raise ValueError("Check resampling configuration")
    idx,sizes=indices(books,np.ones(len(books),bool))
    order=PRIMARY+TARGETS
    values=[]
    for a,b,field in order:
        x=panel[a][field].astype(float)
        y=panel[b][field].astype(float) if b else np.zeros(len(x))
        values.append(x-y)
    raw=np.column_stack(values)[idx]
    if not np.isfinite(raw).all():
        raise ValueError("Invalid contrasts")
    data=titles(raw,sizes) if unit=="title" else raw
    center=data.mean(0)
    rng=np.random.default_rng(SEED[unit])
    trial=np.empty((draws,len(order)))
    for i in range(0,draws,256):
        m=min(256,draws-i)
        trial[i:i+m]=resamples(rng,unit,sizes,m)@data
    rows=[]
    for j,(a,b,field) in enumerate(order):
        plan="gain" if j<len(PRIMARY) else "level"
        count=len(PRIMARY) if plan=="gain" else len(TARGETS)
        tail=0.025/count
        lo,hi,lower,upper=np.quantile(trial[:,j],(0.025,0.975,tail,1-tail))
        v=raw[:,j]
        rows.append(dict(unit="work" if unit=="title" else unit,plan=plan,
                         left=a,right=b,metric=field,n=len(v),works=len(sizes),
                         positive=int((v>0).sum()),negative=int((v<0).sum()),
                         estimate=center[j],lo=lo,hi=hi,lower=lower,upper=upper,
                         correction=count,seed=SEED[unit],draws=draws))
    return rows
