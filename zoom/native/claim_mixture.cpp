// Every prefix of one arbitrary ordering under a mixture of binary Markov chains.
// Sweep forward to join transitions at a displayed position, then backward
// from the known log probability of showing everything. No support enumeration.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <vector>
#include <algorithm>
#include <stdexcept>
namespace py=pybind11;
namespace {
template<class T> using Vec=py::array_t<T,py::array::c_style | py::array::forcecast>;
using D=double;
struct Edge {D p,v,d;};

Vec<D> path(Vec<D> a,Vec<D> b,Vec<D> value,Vec<int> order){
    auto p=a.unchecked<2>(),q=b.unchecked<2>();
    auto w=value.unchecked<1>();
    auto ids=order.unchecked<1>();
    if(p.shape(0)<1||p.shape(0)>4000000||p.shape(1)<1||p.shape(1)>256||
       p.shape(0)!=q.shape(0)||p.shape(1)!=q.shape(1)||
       a.size()>20000000||ids.shape(0)!=p.shape(0)||w.shape(0)!=p.shape(1))
        throw std::invalid_argument("Check layout of Markov observations");
    const int n=p.shape(0),m=p.shape(1);
    Vec<D> out(n+1);
    auto h=out.mutable_unchecked<1>();
    {
        py::gil_scoped_release release;
        std::vector<Edge> v((n+1)*m);
        std::vector<D> remain(m,0.),total(m,0.),scale(m,0.);
        std::vector<int> next(n+1),prev(n+1);
        for(int i=0;i<n;++i){
            next[i]=i+1;
            prev[i]=i-1;
            for(int j=0;j<m;++j){
                D x=p(i,j),y=q(i,j);
                if(!(0.<=x&&x<=y&&y<1.)) throw std::invalid_argument("Check transition");
                v[i*m+j]={x,1.-y,y-x};
                total[j]-=std::log1p(-x);
            }
        }
        prev[n]=n-1;
        for(int j=0;j<m;++j){
            if(!(w(j)>=0. && w(j)<=1.e8)) throw std::invalid_argument("Check values");
            v[n*m+j]={0.,1.,0.};
            scale[j]=-std::expm1(-total[j]);
        }
        for(int t=0;t<n;++t){
            int i=ids(t);
            if(i<0||i>=n||next[i]<0) throw std::invalid_argument("Need a permutation");
            int s=prev[i],r=next[i];
            if(s>=0) next[s]=r;
            prev[r]=s;
            next[i]=-1;
            for(int j=0;j<m;++j){
                Edge& x=v[i*m+j];
                Edge& y=v[r*m+j];
                const D gain=std::log1p((x.p/(x.v+x.d))*(y.v/(y.v+y.d)));
                y={y.p+y.d*x.p, y.v+y.d*x.v, y.d*x.d};
                x.p=gain;
            }
        }
        for(int t=n-1;t>=0;--t){
            D delta=0.;
            for(int j=0;j<m;++j){
                if(scale[j]<=0. || !w(j)) continue;
                D g=v[ids(t)*m+j].p;
                delta+=w(j)*std::exp(-remain[j])*(-std::expm1(-g)/scale[j]);
                remain[j]+=g;
            }
            h(t+1)=delta;
        }
        h(0)=0.;
        for(int t=1;t<=n;++t) h(t)+=h(t-1);
    }
    return out;
}
}
PYBIND11_MODULE(_claim_mixture,m){m.def("prefix",&path);}
