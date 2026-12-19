// An independent baseline. Collapse each fully displayed run into one transition.
// The last blank resets a binary process. No positive association is assumed.
// Scan contiguous allowance columns, computing the logarithm only once per pair.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
template<class T> using Buf=py::array_t<T,py::array::c_style | py::array::forcecast>;
using D=Buf<double>; using I=Buf<int>; using Bits=Buf<bool>;
py::tuple run(D after_zero,D after_one,I charge,I bounds,I caps) {
    auto p=after_zero.unchecked<1>(),q=after_one.unchecked<1>();
    auto c=charge.unchecked<1>(),mark=bounds.unchecked<1>(),bud=caps.unchecked<1>();
    int n=p.shape(0), k=bud.shape(0), B=0;
    if(n<=0 || n>1500000 || q.shape(0)!=n || c.shape(0)!=n || mark.shape(0)!=n
       || k<1 || int64_t(k)*n>100000000) throw std::invalid_argument("invalid claim dimensions");
    for(int j=0;j<k;++j){
        if(bud(j)<0) throw std::invalid_argument("negative budget");
        B=std::max(B,bud(j));
    }
    if(B>1000000 || int64_t(n+2)*(B+1)>45000000) throw std::invalid_argument("gap table too large");
    const int L=B+1;
    int64_t required=0;
    for(int i=0;i<n;++i){
        if(!(0.<=p(i) && p(i)<1. && 0.<=q(i) && q(i)<1.) ||
           c(i)<1 || mark(i)<-1 || mark(i)>1) throw std::invalid_argument("invalid probabilities or charges");
        if(mark(i)>0) required+=c(i);
    }
    for(int j=0;j<k;++j) if(required>bud(j)) throw std::invalid_argument("infeasible locks");

    D out(k); Bits retained({k,n});
    auto val=out.mutable_unchecked<1>();
    auto take=retained.mutable_unchecked<2>();
    int64_t cells=0,edges=0;
    {
        py::gil_scoped_release release;
        std::vector<int> back((n+2)*L,-1);
        std::vector<double> table((n+2)*L,-std::numeric_limits<double>::infinity());
        std::fill_n(table.data(),L,0.);
        for(int t=1;t<=n+1;++t){
            if(t<=n && mark(t-1)>0) continue;
            // Last blank t. Start from t-1, the empty displayed interval.
            double *dst=table.data()+t*L;
            int *trace=back.data()+t*L;
            int cost=0;
            double v0=t==n+1 ? 1. : 1.-p(t-1),v1=t==n+1 ? 1. : 1.-q(t-1);
            for(int s=t-1; s>=0; --s){
                if(s==0 || mark(s-1)<=0){
                    ++edges;
                    cells+=L-cost;
                    const double term=t==n+1 ? 0. : std::log(v0);
                    const double *src=table.data()+s*L;
                    for(int b=cost;b<L;++b){
                        const double value=src[b-cost]+term;
                        if(value>dst[b]){
                            dst[b]=value;
                            trace[b]=s;
                        }
                    }
                }
                if(s==0 || c(s-1)>B-cost || mark(s-1)<0) break;
                cost+=c(s-1);
                const double a=(1.-p(s-1))*v0+p(s-1)*v1;
                v1=(1.-q(s-1))*v0+q(s-1)*v1;
                v0=a;
            }
        }
        for(int j=0;j<k;++j){
            int b=bud(j),t=n+1;
            val(j)=table[t*L+b];
            while(t>0){
                int s=back[t*L+b];
                if(s<0 || s>=t) throw std::logic_error("broken gap trace");
                if(t<=n) take(j,t-1)=false;
                for(int i=s;i<t-1;++i){
                    take(j,i)=true;
                    b-=c(i);
                }
                if(b<0) throw std::logic_error("unbalanced gap trace");
                t=s;
            }
        }
    }
    return py::make_tuple(out,retained,cells,edges,0);
}

PYBIND11_MODULE(_claim_gap,m){m.def("run",&run);}
