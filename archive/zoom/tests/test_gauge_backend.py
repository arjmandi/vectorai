import numpy as np
import pytest

pytest.importorskip("colbandit")
from src.gauge import BASIS,DEFAULT,D,N,extend,modes,unit
from src.gauge_backend import Program


@pytest.mark.parametrize("name",BASIS)
def test_original_interface(name):
    gen=np.random.default_rng(28)
    p=np.r_[0,np.cumsum(gen.integers(6,80,87))]
    doc=gen.normal(size=(p[-1],D)).astype("e")
    q=gen.normal(size=(N,D)).astype("f")
    x=extend(name,doc,unit(doc))
    a=extend(name,q,unit(q))
    reader=Program(x,p)
    assert reader.packed_bytes>0 and reader.flat_bytes>0
    assert reader.n==len(p)-1
    for m in modes(name):
        ids,scores,cost=reader.search(a,m.alpha)
        if m.alpha==DEFAULT:
            reader.verify(a,ids,scores)
        assert ids.shape==scores.shape==(8,)
        assert cost["seconds"]>0 and 0<cost["coverage"]<=1.00001
        if not m.alpha:
            assert cost["coverage"]==1.
