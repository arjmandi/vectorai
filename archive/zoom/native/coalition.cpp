// Forward and reverse passes for a mixture of fixed-cardinality product laws.
// A zero-likelihood "missing slot" never enters the candidate list.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
namespace {
using D = py::array_t<double, py::array::c_style | py::array::forcecast>;
using B = py::array_t<unsigned char, py::array::c_style | py::array::forcecast>;
constexpr int M=4;
using Vec=std::array<double,M+1>;

D kernel(const D& x, const B& links, const B& hits, double tau, double penalty){
    if(x.ndim()!=2 || links.ndim()!=3 || hits.ndim()!=2 ||
       x.shape(0)!=hits.shape(0) || x.shape(1)!=hits.shape(1) ||
       links.shape(0)!=x.shape(0) || links.shape(2)!=x.shape(1) ||
       !(tau>0 && tau<=3 && penalty>=0 && penalty<=10))
        throw std::invalid_argument("Check training dimensions");
    const int n=x.shape(0), p=x.shape(1), L=links.shape(1);
    D result({n,L,3});
    auto a=x.unchecked<2>();
    auto m=links.unchecked<3>();
    auto b=hits.unchecked<2>();
    auto r=result.mutable_unchecked<3>();
    std::vector<double> base(p);
    for(int q=0;q<n;q++){
        int h=0;
        double label=0;
        for(int i=0;i<p;i++){
            base[i]=std::exp(tau*a(q,i));
            if(b(q,i)){++h;label+=a(q,i);}
        }
        if(h>M) throw std::invalid_argument("Too many sources");
        const double loss=std::exp(-penalty);
        for(int l=0;l<L;l++){
            Vec e{1}, dt{}, db{};
            int outside=0;
            for(int i=0;i<p;i++){
                bool miss=m(q,l,i)==0;
                if(miss && b(q,i)) ++outside;
                const double w=base[i]*(miss?loss:1.0);
                for(int k=h;k>0;--k){
                    dt[k]+=w*(dt[k-1]+a(q,i)*e[k-1]);
                    db[k]+=w*(db[k-1]-(miss?e[k-1]:0.0));
                    e[k]+=w*e[k-1];
                }
            }
            if(!(e[h]>0 && std::isfinite(e[h]))) throw std::runtime_error("Invalid partition");
            r(q,l,0)=label*tau-penalty*outside-std::log(e[h]);
            r(q,l,1)=label-dt[h]/e[h];
            r(q,l,2)=-outside-db[h]/e[h];
        }
    }
    return result;
}

// Reverse the positive recurrence. Avoid subtraction of almost equal symmetric sums.
py::tuple law(const D& weights, const D& counts, const D& topics) {
    if(weights.ndim()!=3 || counts.ndim()!=3 || topics.ndim()!=3 ||
       counts.shape(0)!=weights.shape(0) || topics.shape(0)!=weights.shape(0) ||
       weights.shape(1)!=topics.shape(2) || counts.shape(1)!=M+1 ||
       counts.shape(2)!=M+1 || topics.shape(1)!=M+1 || weights.shape(2)<M)
        throw std::invalid_argument("Check prediction dimensions");
    const int n=weights.shape(0), L=weights.shape(1), p=weights.shape(2);
    D share({n,p}), marginal({n,p}), complete({n,L,M});
    auto w=weights.unchecked<3>();
    auto a=counts.unchecked<3>();
    auto b=topics.unchecked<3>();
    auto s=share.mutable_unchecked<2>();
    auto m=marginal.mutable_unchecked<2>();
    auto c=complete.mutable_unchecked<3>();
    std::vector<Vec> prefix(p+1);
    prefix[0][0]=1;
    for(int q=0;q<n;q++){
        for(int i=0;i<p;i++){s(q,i)=0;m(q,i)=0;}
        for(int l=0;l<L;l++){
            for(int i=0;i<p;i++){
                prefix[i+1][0]=1;
                for(int k=1;k<=M;k++)prefix[i+1][k]=prefix[i][k]+w(q,l,i)*prefix[i][k-1];
            }
            Vec d{},v{};
            for(int h=1;h<=M;h++){
                const double z=prefix[p][h];
                if(!(z>0 && std::isfinite(z))) throw std::runtime_error("Invalid normalizer");
                c(q,l,h-1)=a(q,h,h)*b(q,h,l)/z;
                for(int t=h;t<=M;t++){
                    const double mass=a(q,t,h)*b(q,t,l)/z;
                    d[h]+=mass/t;
                    v[h]+=mass;
                }
            }
            for(int i=p-1;i>=0;i--){
                double x=w(q,l,i);
                double ds=0,dm=0;
                for(int h=1;h<=M;h++){
                    ds+=d[h]*prefix[i][h-1];
                    dm+=v[h]*prefix[i][h-1];
                    d[h-1]+=x*d[h];
                    v[h-1]+=x*v[h];
                }
                s(q,i)+=x*ds;
                m(q,i)+=x*dm;
            }
        }
    }
    return py::make_tuple(share,marginal,complete);
}
}
PYBIND11_MODULE(_coalition,m){
    m.def("kernel",&kernel);
    m.def("law",&law);
}
