// Convolution in interval coordinates after factoring the three linear contributions.
// Fused hidden units are contiguous. No vendor BLAS, allocation or parallelism in the loop.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace py = pybind11;
using Vec = py::array_t<float, py::array::c_style>;
namespace {
void require(bool test) {
    if (!test) throw std::invalid_argument("invalid interval stencil");
}
template <int H>
void accumulate(float* __restrict y, const float* __restrict s, const float* __restrict e,
                const float* __restrict p, const float* __restrict b, float scale, int h) {
    const int size = H == 0 ? h : H;
    for (int c = 0; c < size; ++c)
        y[c] += (s[c] + e[c] + p[c]) * scale + b[c];
}
Vec field(Vec start, Vec end, Vec distance, Vec shift, Vec base, Vec scale) {
    require(start.ndim() == 3 && end.ndim() == 3 && distance.ndim() == 3);
    require(base.ndim() == 1 && scale.ndim() == 2 && shift.ndim() == 2);
    const int size = start.shape(1), h = base.shape(0);
    const int n = int(scale.shape(0)) - 4, w = int(scale.shape(1)) - 8;
    require(n > 0 && n <= size && size <= 1000000 && 0 < w && w <= n && h > 0 && h <= 4096);
    require(start.shape(0) == 25 && end.shape(0) == 25 && distance.shape(0) == 25);
    require(end.shape(1) == size && distance.shape(1) >= w+8);
    require(start.shape(2) == h && end.shape(2) == h && distance.shape(2) == h);
    require(shift.shape(0) == 25 && shift.shape(1) == h);
    Vec result({n,w,h});
    const auto *ss = start.data(), *ee = end.data(), *pp = distance.data();
    const auto *bb = shift.data(), *c = base.data(), *rr = scale.data();
    const size_t dp = distance.shape(1);
    auto* out = result.mutable_data();
    py::gil_scoped_release release;
    for (int i = 0; i < n; ++i) {
        float* row = out + static_cast<size_t>(i)*w*h;
        const int stop = std::min(w, n-i);
        for (int d=0; d<w; ++d) std::copy_n(c,h,row+size_t(d)*h);
        for (int u=-2; u<=2; ++u) {
            const int a = i+u;
            if (a < 0 || a >= size) continue;
            const auto* scales = rr + size_t(a+2)*(w+8);
            for (int v=-2; v<=2; ++v) {
                const int lo = std::max(0, -i-v), hi = std::min(stop,size-i-v);
                const size_t k = (u+2)*5+(v+2);
                const auto* s = ss + (k*size+a)*h;
                const auto* b = bb + k*h;
                for (int d=lo; d<hi; ++d) {
                    const int dd = d+v-u+4;
                    const float t = scales[dd];
                    if (t == 0) continue;  // spatial mask on the third convolution
                    const auto* e = ee + (k*size+i+d+v)*h;
                    const auto* p = pp + (k*dp+dd)*h;
                    auto* y = row + size_t(d)*h;
                    if (h == 64) accumulate<64>(y,s,e,p,b,t,h);
                    else accumulate<0>(y,s,e,p,b,t,h);
                }
            }
        }
    }
    return result;
}
}
PYBIND11_MODULE(_diagonal, m) {
    m.def("field", &field);
}
