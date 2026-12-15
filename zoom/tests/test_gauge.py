import numpy as np
import pytest

from experiments.gauge_read import compare
from src.gauge import (
    ANCHOR, BASIS, CONFIGS, D, K, KEYS, N, PINS, RADIUS2, SIZES, anchor,
    answers, characteristics, extend, modes, prefix, select, unit,
)


def sample():
    z=np.random.default_rng(16)
    return z.standard_normal((N,D),dtype="f"),z.standard_normal((44,D)).astype("e")


@pytest.mark.parametrize("basis",BASIS)
def test_invariance(basis):
    q,d=sample()
    v,w=unit(q),unit(d)
    f=extend(basis,q,v).astype(float)
    g=extend(basis,d,w).astype(float)
    f/=np.linalg.norm(f,axis=1,keepdims=True)
    g/=np.linalg.norm(g,axis=1,keepdims=True)
    scale=modes(basis)[0].distance_scale
    ref=v.astype(float)@w.astype(float).T
    target=f@g.T
    np.testing.assert_allclose(1-ref,(1-target)*scale,atol=3e-7,rtol=0.)
    np.testing.assert_array_equal(np.argmax(target,axis=1),np.argmax(ref,axis=1))
    np.testing.assert_array_equal(select(ref.reshape(N,11,4).max(2).sum(0)),
                                  select(target.reshape(N,11,4).max(2).sum(0)))
    if basis in PINS:
        assert np.count_nonzero(anchor(basis))==PINS[basis]
        np.testing.assert_allclose(anchor(basis)@anchor(basis),RADIUS2)


def test_constant_scale_exceptions():
    x=np.array([([1/np.sqrt(n)]*n+[0.]*(D-n)) for n in (1,5,6,7,8,9)],"f")
    q=characteristics(x)
    assert (q["n"],q["above"],q["changed"])==(6,4,2)
    f=extend("six",x,x)
    sixth=np.sort(np.abs(f),axis=1)[:,-6]
    np.testing.assert_array_equal(sixth[[0,1,4,5]],ANCHOR)
    assert np.all(sixth[[2,3]]>ANCHOR)


def test_controls_keep_deterministic_ties():
    h=np.random.default_rng(335)
    z=h.integers(0,12,712)
    ref=h.integers(0,7,len(z))
    p=prefix(z,ref)
    order=sorted(range(len(z)),key=lambda i:(-z[i],i))
    np.testing.assert_array_equal(p["word"],order[:K])
    for n in SIZES:
        expected=sorted(order[:n],key=lambda i:(-ref[i],i))[:K]
        np.testing.assert_array_equal(p[f"prefix{n}"],expected)
    assert len(set(KEYS))==30 and len(CONFIGS)==22


@pytest.mark.parametrize("item",[float("nan"),float("inf"),0.])
def test_bad_row(item):
    q,_=sample()
    q[2,:]=item
    with pytest.raises(ValueError):
        unit(q)


def test_distinct_and_in_range():
    y=np.arange(K,dtype=float)
    a,d=answers(y.astype(int),y,9)
    np.testing.assert_array_equal(a,d)
    for ids,v in ((a-1,d),(a*0,d),(a,d[::-1]),(a,d*100),(a[:-1],d)):
        with pytest.raises(ValueError):
            answers(ids,v,9)
    b=a[None,:]
    order=np.array([b[0,::-1],b[0]+1],dtype="<u2")
    out=compare("fixture",order,np.repeat(b,2,axis=0))
    assert (out["overlap"],out["top"],out["exact"])==(15/16,0,0)
    with pytest.raises(ValueError):
        compare("fixture",order*0,np.repeat(b,2,axis=0))
