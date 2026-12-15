from types import SimpleNamespace

import numpy as np
import pytest

from src.gauge import K,KEYS
from src.gauge_grade import PRIMARY,TARGETS,evaluate,flow,intervals,summarize


def fixture():
    meta=SimpleNamespace(
        n=4,hops=np.array([2,4,3,2]),lengths=np.arange(1,111),needed=np.array([2,1,1,1]),
        rows=np.array([0,0,1,2,3]),addr=np.array([0,1,2,9,10]),evid=np.array([0,1,2,2,4]),
    )
    ranks=np.tile(np.arange(K,dtype="<u2"),(meta.n,len(KEYS),1))
    ranks[0,KEYS.index("raw_packed"),1]=66
    ranks[2,KEYS.index("six_packed"),7]=42
    ranks[3,KEYS.index("six_cb20"),4]=10
    return meta,ranks,np.array([35,37,42,42])


def test_flow():
    direct=np.arange(8)[None,:]
    first=np.array([[1,2,3,4,5,6,9,10]])
    second=np.array([[5,4,2,6,1,7,9,12]])
    v=flow(direct,first,second)
    assert (v["common"],v["dropped"],v["missed"],v["rescued"])==(5,1,1,1)
    assert v["overlap"]==0.75
    with pytest.raises(ValueError):
        flow(direct,first*0,second)


def test_grouped_outcomes():
    meta,ids,b=fixture()
    panel=evaluate(ids,meta)
    np.testing.assert_array_equal(panel["direct"]["complete8"],[1,1,0,0])
    np.testing.assert_array_equal(panel["raw_packed"]["lost"],[1,0,0,0])
    np.testing.assert_array_equal(panel["six_cb20"]["gained"],[0,0,0,1])
    rows=summarize(b,meta.hops,panel)
    assert len(rows)==len(KEYS)*6
    row=next(r for r in rows if r["subset"]=="all" and r["method"]=="six_cb20")
    assert row["n_complete8"]==3 and row["works"]==2
    assert row["n_dropped"]+row["n_common"]+row["n_missed"]+row["n_rescued"]==32
    assert row["work_complete8"]==0.75
    for s in ("question","title"):
        trial=intervals(b,panel,s,101)
        assert len(trial)==len(PRIMARY)+len(TARGETS)==16
        assert trial[-1]["estimate"]==0.25
        assert trial[-1]["lower"]<=trial[-1]["lo"]<=trial[-1]["hi"]<=trial[-1]["upper"]
        assert trial[1]["correction"]==12 and trial[-1]["correction"]==4


def test_changed_orders():
    meta,ids,b=fixture()
    with pytest.raises(ValueError):
        evaluate(ids[:2],meta)
    with pytest.raises(ValueError):
        evaluate(ids*0,meta)
    with pytest.raises(ValueError):
        intervals(b,None,"address")
