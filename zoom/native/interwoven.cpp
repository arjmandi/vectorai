// Longest common subsequence of a target with *some* shuffle of two strings.
// Shuffles preserve order within each string. They need not be readable.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cstdint>
#include <vector>

namespace py = pybind11;
using Vec=py::array_t<int32_t,py::array::c_style>;
static int lcs(Vec first,Vec second,Vec target) {
    auto x=first.unchecked<1>();
    auto y=second.unchecked<1>();
    auto z=target.unchecked<1>();
    auto a=x.shape(0),b=y.shape(0),c=z.shape(0);
    if(a>65536 || b>65536 || c>65536 || (a+1)*(b+1)>10000000 ||
        (a+1)*(b+1)*(c+1)>1000000000)
        throw std::invalid_argument("Excessive workspace");
    std::vector<int> old((a+1)*(b+1)),now(old);
    for(py::ssize_t t=0;t<c;++t) {
        for(py::ssize_t i=0;i<=a;++i) {
            for(py::ssize_t j=0;j<=b;++j) {
                auto k=i*(b+1)+j;
                int v=old[k];
                if(i) {
                    v=std::max(v,now[k-b-1]);
                    if(x(i-1)==z(t)) v=std::max(v,1+old[k-b-1]);
                }
                if(j) {
                    v=std::max(v,now[k-1]);
                    if(y(j-1)==z(t)) v=std::max(v,1+old[k-1]);
                }
                now[k]=v;
            }
        }
        now.swap(old);
    }
    return old.back();
}
PYBIND11_MODULE(_interwoven,m){m.def("lcs",&lcs);}
