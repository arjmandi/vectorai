// Best nonempty legal path at each opening fee. The single null bonus is compared later.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace py = pybind11;
namespace {
template <class T> using View = py::array_t<T, py::array::c_style>;
using I = int32_t;
constexpr double NIL = -std::numeric_limits<double>::infinity();

py::tuple solve(const View<double>& x, const View<double>& fees) {
    if (x.ndim()!=2 || x.shape(1)!=2 || fees.ndim()!=1 || fees.size()<1 ||
        x.shape(0)<1 || x.shape(0)>10000000 || fees.size()>50000)
        throw std::invalid_argument("Check event weights or fees");
    const int n=x.shape(0), k=fees.size();
    View<double> score(k);
    std::vector<I> path, parent(n), offsets;
    const auto* v=x.data();
    double single=NIL, best=NIL;
    int a=-1, b=-1, winner=-1;
    for (int j=0; j<n; ++j) {
        if (!std::isfinite(v[2*j]) || !std::isfinite(v[2*j+1]))
            throw std::invalid_argument("Non-finite score");
        if (v[2*j]>best) { best=v[2*j]; winner=j; }
        if (best+v[2*j+1]>single) { single=best+v[2*j+1]; a=winner; b=j; }
    }
    if (!std::isfinite(single)) throw std::invalid_argument("Invalid interval");
    for (int r=0; r<k; ++r) {
        const double fee=fees.data()[r];
        if (!std::isfinite(fee)) throw std::invalid_argument("Non-finite fee");
        double open=NIL, done=0;
        int i=-1;
        for (int j=0; j<n; ++j) {
            double next=done+v[2*j]-fee;
            if (next>open) { open=next; i=j; }
            double close=open+v[2*j+1];
            if (close>done) { done=close; parent[j]=i; }
            else parent[j]=-1;
        }
        if (!std::isfinite(done) || !std::isfinite(single-fee))
            throw std::invalid_argument("Non-finite value");
        if (path.size()/2 >= static_cast<size_t>(std::numeric_limits<I>::max())-n)
            throw std::length_error("Too many intervals");
        auto block = path.size();
        offsets.push_back(static_cast<I>(block/2));
        if (done == 0) {
            score.mutable_data()[r]=single-fee;
            path.push_back(a); path.push_back(b+1);
        } else {
            score.mutable_data()[r]=done;
            for (int j=n-1; j>=0;) {
                if (parent[j]<0) { --j; continue; }
                path.push_back(j+1);
                path.push_back(parent[j]);
                j=parent[j]-1;
            }
            std::reverse(path.begin()+block,path.end());
        }
    }
    offsets.push_back(static_cast<I>(path.size()/2));
    View<I> tokens({offsets.back(),2}), ptr(offsets.size());
    std::copy(path.begin(),path.end(),tokens.mutable_data());
    std::copy(offsets.begin(),offsets.end(),ptr.mutable_data());
    return py::make_tuple(score,ptr,tokens);
}
}
PYBIND11_MODULE(_enumeration_path,m) { m.def("solve",&solve); }
