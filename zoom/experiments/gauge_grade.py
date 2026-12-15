"""Grade only after all released searches have been captured and checksummed."""

import sys

import numpy as np

from src.edge_data import digest
from src.gauge import CONFIGS, K, KEYS, N
from src.gauge_grade import SEED, evaluate, intervals, summarize
from src.vertex_data import TOTAL, earlier, questions, source, titles
from src.vertex_study import verify

from .gauge_read import file, read, save, verify_stage
from .hop_eval import Evidence
from .volume_data import full, gold


def check_table(b, value, metric, summary):
    observed=value.sum() if metric in ("first_same","exact","packed_exact") else value.mean()
    column="top" if metric=="first_same" else metric
    if not np.isclose(float(summary[column]),observed,rtol=0.,atol=2e-14):
        raise ValueError(f"Bad agreement in book {b} for {metric}")


def assemble(split):
    verify_stage(split)
    verify("GAUGE-"+split.upper()+".sha256",tuple(
        f"results/gauge_{split}_{k}.csv" for k in ("ranks","numerical","work","charges","geometry","hardware")
    ))
    verify("GAUGE-GRADE.sha256",("src/gauge_grade.py","experiments/gauge_grade.py"))
    rows=read(split+"_ranks")
    if (
        tuple(int(r["book"]) for r in rows)!=titles(split)
        or tuple(sum(int(z[k]) for z in rows) for k in ("n","groups","positions"))!=TOTAL[split]
    ):
        raise ValueError("Check cohorts")
    table={(int(r["book"]),r["method"]):r for r in read(split+"_numerical")}
    books,hops,panel=[],[],[]
    for r in rows:
        b=int(r["book"])
        if any(digest(fn(b))!=r[label] for label,fn in (
            ("sha256",file),("archive",earlier),("source",source),("queries",questions)
        )):
            raise ValueError("Altered records")
        meta=Evidence(full(b),gold(b))
        if meta.n!=int(r["n"]) or len(meta.lengths)!=int(r["groups"]):
            raise ValueError("Incompatible evidence")
        with np.load(file(b),allow_pickle=False) as t:
            ids,ref,d=t["ids"],t["reference"],t["distances"]
            if (
                tuple(t["keys"])!=KEYS or ref.shape!=(meta.n,K)
                or d.shape!=(meta.n,len(CONFIGS),K)
                or not np.isfinite(ref).all() or not np.isfinite(d).all()
                or np.max(np.abs(ref))>1.00001
                or np.min(d)<-1e-6 or np.max(d)>2*N+1e-6
                or np.any(np.diff(ref,axis=-1)>0.) or np.any(np.diff(d,axis=-1)<0.)
            ):
                raise ValueError("Unexpected ranking or scores")
        data=evaluate(ids,meta)
        for k,ranks in data.items():
            for m in ("overlap","first_same","exact","packed_overlap","packed_exact"):
                check_table(b,ranks[m],m,table[b,k])
        books.append(np.full(meta.n,b))
        hops.append(meta.hops)
        panel.append(data)
    aggregate={
        k:{m:np.concatenate([t[k][m] for t in panel]) for m in panel[0][k]}
        for k in KEYS
    }
    return np.concatenate(books),np.concatenate(hops),aggregate


def main(split):
    books,hops,panel=assemble(split)
    outcomes=summarize(books,hops,panel)
    paired=[r for unit in SEED for r in intervals(books,panel,unit)]
    for label,rows in (("outcomes",outcomes),("paired",paired)):
        save(split+"_"+label,rows)
    print("verified",split,len(books),len(outcomes),len(paired),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
