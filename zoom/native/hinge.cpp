// Excluding a span incurs its risk. Allow infinite risk when a marker is certain.
// One prefix table and two suffix rows. Every queried item is omitted from both sides.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
template<class T> using Buf = py::array_t<T,py::array::c_style | py::array::forcecast>;
using D = Buf<double>;
using I = Buf<int>;

static constexpr double inf = std::numeric_limits<double>::infinity();

static void pass(const double* old, double* next, const int cap, const int cost,
                 const double miss) {
    for(int b=0;b<=cap;++b) {
        const double exclude = old[b]+miss;
        next[b] = cost>b ? exclude : std::min(exclude,old[b-cost]);
    }
}

static double join(const double* prefix, const double* suffix, const int budget) {
    double best=inf;
    for(int k=0;k<=budget;++k) best=std::min(best,prefix[k]+suffix[budget-k]);
    return best;
}

static D penalties(D prob,I price,I limits,bool entire) {
    auto p=prob.unchecked<1>();
    auto c=price.unchecked<1>();
    auto x=limits.unchecked<1>();
    if(p.shape(0)<1 || p.shape(0)>1500000 || c.shape(0)!=p.shape(0) ||
       x.shape(0)<1 || x.shape(0)>10000 || p.shape(0)*x.shape(0)>10000000)
        throw std::invalid_argument("Check field size");
    const int n=p.shape(0), k=x.shape(0);
    int cap=0;
    for(int h=0;h<k;++h) {
        if(x(h)<0 || x(h)>1000000) throw std::invalid_argument("Invalid word allowance");
        cap=std::max(cap,x(h));
    }
    const int step=cap+1;
    if(int64_t(n+1)*step>40000000)
        throw std::invalid_argument("Prefix table is too large");
    std::vector<double> cost(n);
    for(int j=0;j<n;++j) {
        if(!std::isfinite(p(j)) || p(j)<0. || p(j)>1. || c(j)<1)
            throw std::invalid_argument("Expected a probability and a positive word count");
        cost[j]=entire ? (p(j)==1. ? inf : -std::log1p(-p(j))) : p(j);
    }
    D value({n,k,2});
    auto y=value.mutable_unchecked<3>();
    {
        py::gil_scoped_release release;
        std::vector<double> prefix((n+1)*step,0.);
        std::vector<double> suffix(step,0.), scratch(step);
        for(int j=0;j<n;++j)
            pass(&prefix[j*step],&prefix[(j+1)*step],cap,c(j),cost[j]);
        for(int j=n-1;j>=0;--j) {
            for(int h=0;h<k;++h) {
                y(j,h,0)=join(&prefix[j*step],suffix.data(),x(h));
                y(j,h,1)=join(&prefix[j*step],suffix.data(),x(h)-c(j));
            }
            pass(suffix.data(),scratch.data(),cap,c(j),cost[j]);
            suffix.swap(scratch);
        }
    }
    return value;
}

PYBIND11_MODULE(_hinge,m) { m.def("penalties",&penalties); }
