// Word level observations. No other question, answer key or fitted threshold.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace py = pybind11;
template<class T> using Row = py::array_t<T, py::array::c_style>;
using F = Row<float>;
using I = Row<int32_t>;

F measure(F values, I ptr) {
    if (values.ndim()!=2 || values.shape(0)!=32 || values.shape(1)<3 ||
        values.shape(1)>512*300 || ptr.ndim()!=1 || ptr.size()<2 || ptr.size()>513)
        throw std::invalid_argument("Check token matrix");
    const int n=static_cast<int>(ptr.size()-1);
    const int w=static_cast<int>(values.shape(1));
    const auto p=ptr.data();
    if (p[0] || p[n]!=w) throw std::invalid_argument("Check final offset");
    for (int i=0; i<n; ++i)
        if (p[i+1]<0 || p[i+1]>w || p[i+1]-p[i]<3 || p[i+1]-p[i]>300)
            throw std::invalid_argument("Check passage length");
    F out({5,32,n});
    auto a=values.data();
    auto dest=out.mutable_data();
    const int width=32*n;
    for (int j=0; j<32; ++j) {
        const auto row=a+j*w;
        for (int i=0; i<n; ++i) {
            const int c=p[i], e=p[i+1];
            float first=-INFINITY, next=-INFINITY;
            int at=c;
            double sum=0., square=0.;
            for (int t=c; t<e; ++t) {
                const float v=row[t];
                if (!(v>=-2.f && v<=2.f)) throw std::invalid_argument("Invalid similarity");
                sum+=v;
                square+=static_cast<double>(v)*v;
                if (v>first) {
                    next=first; first=v; at=t;
                } else if (v>next) next=v;
            }
            const double mean=sum/(e-c);
            const int k=j*n+i;
            dest[k]=first;
            dest[k+width]=first-next;
            dest[k+2*width]=static_cast<float>(mean);
            dest[k+3*width]=static_cast<float>(std::sqrt(std::max(0.,square/(e-c)-mean*mean)));
            dest[k+4*width]=static_cast<float>(at-c)/(e-c-1);
        }
    }
    return out;
}

PYBIND11_MODULE(_role, m) {
    m.def("measure",&measure,py::arg("values").noconvert(),py::arg("ptr").noconvert());
}
