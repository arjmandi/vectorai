// Int8 late interaction. Batch scheduling must not change any dot product.
// Supports a portable integer loop and the 96-coordinate ARM dot product.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#ifdef __ARM_FEATURE_DOTPROD
#include <arm_neon.h>
#endif

namespace py = pybind11;
template<class T> using A = py::array_t<T, py::array::c_style>;
using F = A<float>;
using B = A<int8_t>;
using I = A<int64_t>;

static inline int dot(const int8_t* a, const int8_t* b, int d) {
#ifdef __ARM_FEATURE_DOTPROD
    if (d == 96) {
        int32x4_t s = vdupq_n_s32(0), t = vdupq_n_s32(0);
        for (int j = 0; j < 96; j += 32) {
            s = vdotq_s32(s, vld1q_s8(a+j), vld1q_s8(b+j));
            t = vdotq_s32(t, vld1q_s8(a+j+16), vld1q_s8(b+j+16));
        }
        return vaddvq_s32(vaddq_s32(s, t));
    }
#endif
    int v = 0;
    for (int j = 0; j < d; ++j) v += int(a[j]) * b[j];
    return v;
}

static F response(B q, F qs, B docs, F ds, I start, I ids) {
    if (q.ndim()!=2 || docs.ndim()!=2 || start.ndim()!=1 || ids.ndim()!=1 ||
        qs.ndim()!=1 || ds.ndim()!=1 || q.shape(1)!=docs.shape(1) ||
        q.shape(0)!=qs.size() || docs.shape(0)!=ds.size() ||
        q.shape(0)<1 || q.shape(1)<1 || q.shape(1)>1024 || start.size()<2) {
        throw std::invalid_argument("Check token, scale and address shapes");
    }
    const int d = q.shape(1);
    const auto m = q.shape(0);
    F out({ids.size(), m});
    const auto* names = ids.data();
    const auto* ptr = start.data();
    const auto* x = q.data();
    const auto* y = docs.data();
    const auto* scale = ds.data();
    auto* r = out.mutable_data();
    for (py::ssize_t a=0; a<ids.size(); ++a) {
        int64_t i = names[a];
        if (i<0 || i>=start.size()-1 || ptr[i]<0 || ptr[i]>=ptr[i+1] ||
            ptr[i+1]>docs.shape(0)) throw std::invalid_argument("Invalid range");
        auto last = ptr[i+1];
        // Consume a document only when requested. A maximum may be negative.
        for (py::ssize_t l=0; l<m; ++l) {
            float best = -std::numeric_limits<float>::infinity();
            const auto* key = x + d*l;
            for (auto k=ptr[i]; k<last; ++k)
                best = std::max(best, dot(key, y + d*k, d) * scale[k]);
            r[a*m+l] = best * qs.data()[l];
        }
    }
    return out;
}

PYBIND11_MODULE(_demand, m) {
    m.def("response", &response);
}
