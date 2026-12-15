// Character addresses of all accepted relation answers in a single sentence.
// Layout per row: little-endian bit mask, then varint counts and gap/length pairs.
// The denominator for a null is the two endpoints at position zero.
#include <pybind11/numpy.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <algorithm>

namespace py = pybind11;
namespace {
template <class T> using A = py::array_t<T, py::array::c_style>;
using Buf = std::vector<uint8_t>;

void number(Buf& dst, unsigned x) {
    while (x >= 128) {
        dst.push_back(uint8_t(128 | (x & 127)));
        x >>= 7;
    }
    dst.push_back(uint8_t(x));
}

py::list records(const A<float>& scores, const A<int32_t>& left, const A<int32_t>& right,
                 const A<int32_t>& roles, double cut, bool many) {
    if (scores.ndim()!=4 || scores.shape(3)!=2 ||
        left.ndim()!=2 || right.ndim()!=2 || scores.shape(0)!=left.shape(0) ||
        scores.shape(0)!=right.shape(0) || scores.shape(1)!=left.shape(1) ||
        scores.shape(1)!=right.shape(1) || roles.ndim()!=1 ||
        roles.size()<1 || roles.size()>32 || scores.shape(2)<1 || scores.shape(1)<2 ||
        scores.size()>500000000 || !std::isfinite(cut))
        throw std::invalid_argument("Check writer outputs");
    const int size=int(scores.shape(0)), n=int(scores.shape(1)), r=int(scores.shape(2));
    const auto *fields=scores.data();
    const auto *l=left.data(), *h=right.data();
    const auto *ix=roles.data();
    for (int t=0; t<roles.size(); ++t) {
        if (ix[t]<0 || ix[t]>=r) throw std::out_of_range("Unknown source role");
    }
    std::vector<int> parent(n);
    std::vector<std::pair<int,int>> path;
    std::vector<Buf> storage(size);
    const int width=int((roles.size()+7)/8);
    {
        py::gil_scoped_release release;
        for (int j=0; j<size; ++j) {
            Buf& data=storage[j];
            data.resize(width,0);
            for (int t=0; t<roles.size(); ++t) {
                const auto *v=fields+2*(j*n*r+ix[t]);
                double start=-INFINITY,best=-INFINITY,inside=-INFINITY,outside=0.;
                int best_at=-1, first=-1,last=-1, at=-1;
                for (int i=0; i<n; ++i) {
                    const int k=j*n+i;
                    parent[i]=-1;
                    if (h[k]==0) continue;
                    if (l[k]<0 || l[k]>=h[k]) throw std::invalid_argument("Invalid text interval");
                    const double a=float(v[2*i*r]-v[0]), b=float(v[2*i*r+1]-v[1]);
                    if (!std::isfinite(a)||!std::isfinite(b))
                        throw std::invalid_argument("Non-finite endpoint");
                    if (a>start) {start=a;best_at=i;}
                    if (start+b>best) {best=start+b;first=best_at;last=i;}
                    if (many) {
                        if (outside+a>inside) {inside=outside+a;at=i;}
                        if (inside+b>outside) {outside=inside+b;parent[i]=at;}
                    }
                }
                if (!(best>cut)) continue;
                data[t/8]|=uint8_t(1u<<(t%8));
                path.clear();
                if (many && outside>0.) {
                    for (int i=n-1; i>=0;) {
                        if (parent[i]<0) {--i; continue;}
                        path.emplace_back(parent[i],i);
                        i=parent[i]-1;
                    }
                }
                if (path.empty()) path.emplace_back(first,last);
                number(data,unsigned(path.size()));
                int prev=0;
                for (auto k=path.rbegin(); k!=path.rend(); ++k) {
                    const int x=l[j*n+k->first], y=h[j*n+k->second];
                    if (x<prev || y<=x) throw std::invalid_argument("Reversed quotation");
                    number(data,unsigned(x-prev));
                    number(data,unsigned(y-x-1));
                    prev=y;
                }
            }
        }
    }
    py::list result;
    for (const auto& data:storage)
        result.append(py::bytes(reinterpret_cast<const char*>(data.data()), data.size()));
    return result;
}
}

PYBIND11_MODULE(_absence_queries,m) {
    m.def("records",&records,py::arg("scores").noconvert(),py::arg("left").noconvert(),
          py::arg("right").noconvert(),py::arg("roles").noconvert(),py::arg("cut"),py::arg("many"));
}
