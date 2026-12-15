// Independent completion and expected-count controls. One vector of best values
// with keep/skip backpointers. No dependence law is fitted or evaluated here.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
template<class T> using Buf=py::array_t<T,py::array::c_style | py::array::forcecast>;
using D=Buf<double>; using I=Buf<int>; using Bits=Buf<bool>;
py::tuple run(D rewards,I charge,I bounds,I caps){
    auto r=rewards.unchecked<1>();
    auto c=charge.unchecked<1>(),k=bounds.unchecked<1>(),x=caps.unchecked<1>();
    int n=r.shape(0),m=x.shape(0),B=0;
    if(n<=0 || n>1500000 || c.shape(0)!=n || k.shape(0)!=n || m<=0 ||
       int64_t(m)*n>100000000) throw std::invalid_argument("invalid claim dimensions");
    int64_t forced=0;
    for(int i=0;i<n;++i){
        if(!std::isfinite(r(i)) || c(i)<1 || k(i)<-1 || k(i)>1)
            throw std::invalid_argument("check payments, costs and locks");
        if(k(i)>0) forced+=c(i);
    }
    for(int j=0;j<m;++j){
        if(x(j)<forced || x(j)>1000000) throw std::invalid_argument("invalid allowance");
        B=std::max(B,x(j));
    }
    if(int64_t(n)*(B+1)>100000000) throw std::invalid_argument("table too large");
    D score(m); Bits answer({m,n});
    auto val=score.mutable_unchecked<1>(); auto choice=answer.mutable_unchecked<2>();
    {
        py::gil_scoped_release release;
        std::vector<double> best(B+1,0.);
        std::vector<unsigned char> trace(n*(B+1),0);
        for(int i=0;i<n;++i){
            if(k(i)<0) continue;
            const double payment=r(i);
            const int cost=c(i);
            for(int j=B;j>=cost;--j){
                const double with=payment+best[j-cost];
                if(k(i)>0 || with>best[j]){
                    trace[i*(B+1)+j]=1;
                    best[j]=with;
                }
            }
            if(k(i)>0) std::fill_n(best.begin(),cost,-std::numeric_limits<double>::infinity());
        }
        for(int j=0;j<m;++j){
            int b=x(j);
            val(j)=best[b];
            for(int i=n-1;i>=0;--i){
                choice(j,i)=trace[i*(B+1)+b];
                if(choice(j,i)) b-=c(i);
            }
        }
    }
    return py::make_tuple(score,answer);
}
PYBIND11_MODULE(_claim_add,m){m.def("run",&run);}
