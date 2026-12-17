// Independent groups of path energies. Factor once for all signal channels.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template <class T> using A = py::array_t<T, py::array::c_style>;
void check(bool ok) {
    if (!ok) throw std::invalid_argument("Check positive anchors, path edges and packed channels");
}

template<class T>
A<T> solve(A<T> m, A<T> c, A<T> x, bool weighted) {
    check(m.ndim()==3 && c.ndim()==3 && x.ndim()==4);
    for (int d=0; d<3; ++d)
        check(m.shape(d)>0 && m.shape(d)==c.shape(d) && m.shape(d)==x.shape(d));
    const auto b=m.shape(0), n=m.shape(1), g=m.shape(2), k=x.shape(3);
    check(k>0 && k<=4096);
    A<T> out(std::vector<py::ssize_t>{b,n,g,k});
    const T *p=m.data(), *e=c.data(), *y=x.data();
    T *z=out.mutable_data();
    {
        py::gil_scoped_release release;
        std::vector<double> carry(g), q(n*g);
        for (py::ssize_t j=0; j<b; ++j) {
            std::fill(carry.begin(),carry.end(),0.);
            const auto first=j*n*g;
            for (py::ssize_t i=0; i<n; ++i) {
                for (py::ssize_t h=0; h<g; ++h) {
                    const auto a=i*g+h, r=first+a;
                    const double mass=p[r], edge=e[r], left=i?e[r-g]:0.;
                    check(mass>0 && edge>=0 && std::isfinite(mass+edge) &&
                          (i+1<n || edge==0));
                    const double anchor=mass+carry[h];
                    const double inv=1./(anchor+edge);
                    // Replace a subtraction of nearly equal conductances by
                    // the series combination of the prefix and this edge.
                    q[a]=edge*inv;
                    carry[h]=anchor*q[a];
                    const double w=(weighted?mass:1.)*inv, w0=left*inv;
                    const auto offset=r*k;
                    if (i) {
                        for (py::ssize_t t=0; t<k; ++t)
                            z[offset+t]=T(y[offset+t]*w+z[offset-g*k+t]*w0);
                    } else {
                        for (py::ssize_t t=0; t<k; ++t)
                            z[offset+t]=T(y[offset+t]*w);
                    }
                }
            }
            for (py::ssize_t a=(n-1)*g; a-->0;) {
                const auto offset=(first+a)*k;
                for (py::ssize_t t=0; t<k; ++t)
                    z[offset+t]=T(z[offset+t]+q[a]*z[offset+g*k+t]);
            }
        }
    }
    return out;
}
}

PYBIND11_MODULE(_feather,m) {
    m.def("f32",&solve<float>,py::arg("mass").noconvert(),py::arg("edges").noconvert(),
          py::arg("signal").noconvert(),py::arg("weighted"));
    m.def("f64",&solve<double>,py::arg("mass").noconvert(),py::arg("edges").noconvert(),
          py::arg("signal").noconvert(),py::arg("weighted"));
}
