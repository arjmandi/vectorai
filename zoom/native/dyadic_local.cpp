// Cheap local switch calculation for independent rows. No exact guarantee.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
template <class T>
using Buf = py::array_t<T, py::array::c_style | py::array::forcecast>;

struct Block {
    int first;
    int64_t fee;
    double prob;
};

py::tuple run(Buf<double> prob, Buf<int> fees) {
    auto p = prob.unchecked<1>();
    auto c = fees.unchecked<1>();
    if(p.shape(0)<1 || p.shape(0)>5000000 || c.shape(0)!=p.shape(0))
        throw std::invalid_argument("Check input size");
    const int n = int(p.shape(0));
    std::vector<int> idx;
    std::vector<double> rate(n,0.);
    std::vector<Block> stack;
    for (int i=0;i<n;++i) {
        if(!(0.<=p(i) && p(i)<1.) || c(i)<1)
            throw std::invalid_argument("Invalid probability or cost");
        rate[i]=-std::log1p(-p(i))/c(i);
        if(p(i)>0.) idx.push_back(i);
    }
    {
        py::gil_scoped_release release;
        std::sort(idx.begin(),idx.end(),[&](int i,int j) {
            return rate[i]>rate[j] || (rate[i]==rate[j] && i<j);
        });
        for(int j=0;j<int(idx.size());++j) {
            int i=idx[j];
            Block b{j,c(i),p(i)};
            while(!stack.empty()) {
                const auto a=stack.back();
                if (double(b.fee)*a.prob*(1-b.prob) > double(a.fee)*b.prob) break;
                b.first=a.first;
                b.fee+=a.fee;
                b.prob+=a.prob*(1.-b.prob);
                stack.pop_back();
            }
            stack.push_back(b);
        }
    }
    int k=int(stack.size());
    Buf<int> order(idx.size()), ends(k+1);
    Buf<int64_t> cost(k+1);
    Buf<double> masses(k+1), slopes(k);
    std::copy(idx.begin(),idx.end(),order.mutable_data());
    cost.mutable_data()[0]=0;
    for(int j=0;j<k;++j) {
        ends.mutable_data()[j]=stack[j].first;
        cost.mutable_data()[j+1]=cost.data()[j]+stack[j].fee;
    }
    ends.mutable_data()[k]=int(idx.size());
    double tail=0., correction=0.;
    masses.mutable_data()[k]=0.;
    for(int j=k-1;j>=0;--j) {
        const auto& b=stack[j];
        slopes.mutable_data()[j]=tail+std::log(b.prob)-std::log(double(b.fee));
        for(int m=ends.data()[j+1]-1;m>=b.first;--m) {
            double diff=std::log1p(-p(idx[m]))-correction;
            double updated=tail+diff;
            correction=(updated-tail)-diff;
            tail=updated;
        }
        masses.mutable_data()[j]=tail;
    }
    return py::make_tuple(order,ends,cost,masses,slopes);
}

PYBIND11_MODULE(_dyadic_local,m) { m.def("run",&run); }
