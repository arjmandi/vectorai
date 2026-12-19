// Input limits for the integer work-allocation kernels. Each gain is per block.
#pragma once
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py=pybind11;
namespace oak {
using cents=std::int64_t;
using I=py::array_t<int,py::array::c_style>;
using D=py::array_t<cents,py::array::c_style>;
using B=py::array_t<std::int8_t,py::array::c_style>;
constexpr int maxdepth=16;
constexpr cents impossible=std::numeric_limits<cents>::min()/4;

inline void check(bool valid) {
    if(!valid) throw std::invalid_argument("Check gain dimensions, range or allowance");
}

inline void accept(const I& data,int required=0) {
    check(data.ndim()==2 && data.shape(0)>0 && data.size()<=50000000 &&
          data.shape(1)>=1 && data.shape(1)<=maxdepth &&
          (!required || data.shape(1)==required));
    for(py::ssize_t t=0;t<data.size();++t)
        check(data.data()[t]>=-1000000000 && data.data()[t]<=1000000000);
}

// A transparent quadratic reference. V(k) requires exactly k units of work.
inline D reference(const I& data) {
    accept(data);
    check(data.size()<=100000);
    const int b=int(data.shape(1)),n=int(data.shape(0));
    D curve(n*b+1);
    auto v=curve.mutable_data();
    v[0]=0;
    for(int i=0;i<n;++i) {
        const int* gains=data.data()+i*b;
        std::array<cents,maxdepth+1> u={};
        for(int d=0;d<b;++d) u[d+1]=u[d]+gains[d];
        for(int k=(i+1)*b;k>0;--k) {
            cents best=impossible;
            for(int j=std::max(0,k-i*b);j<=std::min(b,k);++j)
                best=std::max(best,v[k-j]+u[j]);
            v[k]=best;
        }
    }
    return curve;
}
}
