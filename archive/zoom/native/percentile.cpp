// Count ordered title draws on an integer grid. One polynomial factor per iteration.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Count = __uint128_t;

// Avoid a cast through floating point when crossing the language boundary.
static py::int_ number(Count v) {
    py::int_ hi(static_cast<std::uint64_t>(v >> 64));
    py::int_ lo(static_cast<std::uint64_t>(v));
    return hi.attr("__lshift__")(64).attr("__add__")(lo).cast<py::int_>();
}

static py::dict histogram(const std::vector<int>& weights) {
    int n = int(weights.size());
    if (n<1 || n>19) throw std::invalid_argument("Need one to nineteen units");
    const auto [low, high] = std::minmax_element(weights.begin(),weights.end());
    if (*low < -200000 || *high > 200000) throw std::invalid_argument("Grid out of range");
    int width=*high-*low;
    std::vector<Count> a(1,1);
    Count total=1;
    long long expected=0;
    for (int v:weights) expected+=v-*low;
    for (int j=1; j<=n; ++j) {
        std::vector<Count> b(1+width*j,0);
        for (int v:weights) {
            Count* dest=b.data()+(v-*low);
            for (std::size_t k=0; k<a.size(); ++k) dest[k]+=a[k];
        }
        total*=n;
        a.swap(b);
    }
    Count mass=0, below=0, above=0;
    Count moment=0;
    std::vector<int> quantiles(8);
    const int tails[4]={1,3,117,119};
    Count targets[8];
    bool filled[8]={};
    for (int j=0; j<8; ++j)
        targets[j]=std::min(total-1,(total-1)*tails[j/2]/120 + j%2);
    for (int k=0; k<int(a.size()); ++k) {
        const int value=k+n*(*low);
        mass+=a[k];
        moment+=a[k]*k;
        if (value<=-n) below+=a[k];
        if (value<=0) above+=a[k];
        for (int j=0; j<8; ++j) {
            if (!filled[j] && mass>targets[j]) {
                quantiles[j]=value;
                filled[j]=true;
            }
        }
    }
    if (mass!=total || moment!=total*expected || std::count(filled,filled+8,true)!=8)
        throw std::runtime_error("Moment or quantile check failed");
    py::dict res;
    res["totals"]=number(total);
    res["strict"]=number(below);
    res["weak"]=number(above);
    res["ranks"]=quantiles;
    return res;
}

PYBIND11_MODULE(_percentile,m) {
    m.def("histogram",&histogram);
}
