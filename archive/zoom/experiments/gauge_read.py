"""Run the pinned published kernel, without retrieving any benchmark labels."""

import csv
import json
import sys
import time

import numpy as np

from src.data import RESULTS, ROOT
from src.edge_data import digest
from src.gauge import (
    BASIS, CONFIGS, DEFAULT, HOME, K, KEYS, NAMES, characteristics, extend, modes, prefix, select, unit,
)
from src.last_live import Coarse, Full
from src.vertex_atlas import BANK, Atlas
from src.vertex_data import N, TOTAL, earlier, load, ptr, questions, source, titles
from src.vertex_packet import restore
from src.vertex_study import folder, pack, read_csv, verify


def save(name, table):
    dest=RESULTS/("gauge_"+name+".csv")
    temp=dest.with_suffix(".stage")
    with temp.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    temp.replace(dest)


def read(name):
    with (RESULTS/("gauge_"+name+".csv")).open() as f:
        return list(csv.DictReader(f))


def verify_stage(split):
    if split not in ("val","test"):
        raise ValueError("Check stage")
    for item in ("GAUGE","GAUGE-CHECK","GAUGE-READ","VERTICES-CHOICES",
                 "VERTICES-"+split.upper()+"-READY","VERTICES-"+split.upper()+"_ASK",
                 "VERTICES-"+split.upper()+"_DOCS","VERTICES-ATLAS"):
        verify(item+".sha256")
    if split=="test":
        verify("GAUGE-VAL.sha256",("results/gauge_val_ranks.csv","results/gauge_val_numerical.csv"))


def cheap(b,split,shared):
    meta=next(r for r in read_csv(split+"_seals") if int(r["book"])==b)
    if digest(folder(b)/"sealed.json")!=meta["seal"]:
        raise ValueError("Replaced record")
    key="word_gradient_1" if split=="val" else "word"
    row=next(r for r in read_csv(split+"_records") if int(r["book"])==b and r["key"]==key)
    file=pack(b,row["sha256"])
    if digest(file)!=row["sha256"] or row["fit"]!="gradient" or int(row["probes"])!=256:
        raise ValueError("Different initial reader")
    return Coarse(restore(file.read_bytes(),shared,bytes.fromhex(meta["source"])))


def controls(b,split,q,x,p,shared):
    master=Full(x,p)
    proposal=cheap(b,split,shared)
    with np.load(earlier(b),allow_pickle=False) as t:
        saved=t["scores"]
    addresses={k:[] for k in NAMES}
    scores=[]
    elapsed=0.0
    projection=0.0
    for i,z in enumerate(q):
        start=time.perf_counter()
        values=master.full(z,128)
        elapsed+=time.perf_counter()-start
        scores.append(values)
        start=time.perf_counter()
        coarse=proposal.full(z)
        projection+=time.perf_counter()-start
        orders=prefix(coarse,values)
        orders.update(direct=select(values),archive=select(saved[i]))
        for name in NAMES:
            addresses[name].append(orders[name])
    return {k:np.stack(v).astype("<u2") for k,v in addresses.items()},np.stack(scores),elapsed,projection


def official(x,q,p,normalized,ask,name):
    from src.gauge_backend import Program

    now=time.perf_counter()
    case=extend(name,x,normalized)
    args=extend(name,q,ask)
    transform=time.perf_counter()-now
    reader=Program(case,p)
    checks=0
    out=[]
    ticks=[]
    for mode in modes(name):
        ids=np.empty((len(args),K),"<u2")
        scores=np.empty((len(args),K))
        costs=[]
        for i,z in enumerate(args):
            ids[i],scores[i],stats=reader.search(z,mode.alpha)
            costs.append(stats)
            if i==0 and mode.alpha==DEFAULT:
                reader.verify(z,ids[i],scores[i])
                checks+=1
        aggregate={k:sum(r[k] for r in costs) for k in costs[0]}
        out.append((mode,ids,scores))
        ticks.append(dict(method=mode.key,**aggregate))
    if checks!=1:
        raise ValueError("Check wrapper parity")
    return out,ticks,dict(
        basis=name,dim=case.shape[1],transform=transform,prepare=reader.seconds,
        packed=reader.packed_bytes,flat=reader.flat_bytes,verified=checks
    )


def compare(key,order,base):
    n=len(order)
    if (
        order.shape!=(n,K) or order.dtype!=np.uint16 or base.shape!=order.shape
        or np.any(np.diff(np.sort(order.astype(int),axis=-1),axis=1)==0)
    ):
        raise ValueError("Invalid answer")
    overlap=int((order[:,:,None]==base[:,None,:]).any(axis=2).sum())
    return dict(method=key,overlap=overlap/(K*n),top=int(np.sum(order[:,0]==base[:,0])),
                exact=int(np.sum((order==base).all(1))))


def file(b):
    return HOME/f"results-{b}.npz"


def store(b,addresses,scores,loss):
    if set(addresses)!=set(KEYS) or len(loss)!=len(CONFIGS):
        raise ValueError("Incomplete menu")
    fn=file(b)
    temp=fn.with_suffix(".stage.npz")
    capture=dict(keys=np.array(KEYS),ids=np.stack([addresses[k] for k in KEYS],axis=1),
                 reference=np.take_along_axis(scores,addresses["direct"],axis=1),
                 distances=np.stack(loss,axis=1))
    np.savez_compressed(temp,**capture)
    temp.replace(fn)
    with np.load(fn,allow_pickle=False) as t:
        for k in capture:
            np.testing.assert_array_equal(t[k],capture[k])
    return digest(fn)


def book(b,split,shared):
    q=load(b,"ask")
    x=load(b)
    p=ptr(b)
    start=time.perf_counter()
    a=unit(q)
    v=unit(x)
    normal=time.perf_counter()-start
    geometry=[dict(book=b,side=role,**characteristics(z)) for role,z in (("query",a),("document",v))]
    order,scores,direct_time,early_time=controls(b,split,a,v,p,shared)
    n=len(q)
    base=order["direct"]
    tables=[]
    charges=[]
    loss=[]
    for key in BASIS:
        runs,ticks,prep=official(x,q,p,v,a,key)
        charges.append(dict(book=b,n=n,groups=len(p)-1,positions=len(x),**prep))
        for (mode,ids,dist),tick in zip(runs,ticks,strict=True):
            if tick["method"]!=mode.key or mode.key in order:
                raise ValueError("Changed option")
            order[mode.key]=ids
            expected=N*(1-np.take_along_axis(scores,ids,axis=1))
            delta=dist*mode.distance_scale-expected
            loss.append(dist)
            tables.append(dict(
                book=b,n=n,**tick,mean_gap=delta.mean(),mean_abs=np.abs(delta).mean(),
                max_error=np.abs(delta).max(),min_gap=delta.min(),max_gap=delta.max(),
            ))
        print("basis",split,b,key,round(time.perf_counter()-start,3),flush=True)
    quality=[]
    for name in KEYS:
        selfref=order[name.split("_")[0]+"_packed"] if name not in NAMES else base
        relative=compare(name,order[name],selfref)
        quality.append(dict(book=b,n=n,**compare(name,order[name],base),packed_overlap=relative["overlap"],
                            packed_exact=relative["exact"]))
    row=dict(book=b,n=n,groups=len(p)-1,positions=len(x),normal=normal,direct=direct_time,
             coarse=early_time,source=digest(source(b)),queries=digest(questions(b)),
             archive=digest(earlier(b)),sha256=store(b,order,scores,loss))
    return dict(geometry=geometry,charges=charges,work=tables,numerical=quality,ranks=[row])


def main(split):
    from src.gauge_backend import release
    verify_stage(split)
    meta=release()
    HOME.mkdir(exist_ok=True,parents=True)
    if digest(BANK)!=read_csv("atlas")[0]["sha256"]:
        raise ValueError("Wrong dictionary")
    shared=Atlas.read(BANK.read_bytes())
    # A partial receipt is reusable only with identical inputs and programs.
    seal={
        key:digest(ROOT/(key+".sha256")) for key in ("GAUGE","GAUGE-CHECK","GAUGE-READ")
    }
    start=time.perf_counter()
    rows={}
    for b in titles(split):
        checkpoint=HOME/f"receipt-{b}.json"
        if checkpoint.is_file():
            record=json.loads(checkpoint.read_bytes())
            saved=record["rows"]
            entry,=saved["ranks"]
            if (
                record["seal"]!=seal or record["build"]!=meta or digest(file(b))!=entry["sha256"]
                or digest(source(b))!=entry["source"] or digest(questions(b))!=entry["queries"]
                or digest(earlier(b))!=entry["archive"]
            ):
                raise ValueError("Use a fresh destination for different files")
            print("verified previous book",b,flush=True)
        else:
            saved=book(b,split,shared)
            stage=checkpoint.with_suffix(".stage")
            stage.write_text(json.dumps(dict(build=meta,rows=saved,seal=seal),allow_nan=False))
            stage.replace(checkpoint)
        for key,table in saved.items():
            rows.setdefault(key,[]).extend(table)
        print("complete",split,b,round(time.perf_counter()-start,3),flush=True)
    if tuple(sum(z[k] for z in rows["ranks"]) for k in ("n","groups","positions"))!=TOTAL[split]:
        raise ArithmeticError("Wrong population")
    for k,data in rows.items():
        save(split+"_"+k,data)
    save(split+"_hardware",[meta])
    print("verified",split,len(rows["numerical"]),round(time.perf_counter()-start,3),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
