// All forced alternatives of a linear knapsack objective in one pair of scans.
// The output matrix is indexed first by the forced bit, then by source position.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
template <class T>
using Buf = py::array_t<T, py::array::c_style | py::array::forcecast>;

py::tuple both(Buf<double> values, Buf<int> costs, Buf<int> lock, int cap) {
    auto x = values.unchecked<1>();
    auto c = costs.unchecked<1>();
    auto z = lock.unchecked<1>();
    if (x.shape(0) < 1 || x.shape(0) > 1000000 ||
        c.shape(0) != x.shape(0) || z.shape(0) != x.shape(0) || cap < 0)
        throw std::invalid_argument("Check inputs to forced decisions");
    int n = (int)x.shape(0);
    int64_t total = 0, required = 0;
    for (int i = 0; i < n; ++i) {
        if (c(i) <= 0 || !std::isfinite(x(i)) || std::abs(x(i)) > 1e200 ||
            z(i) < -1 || z(i) > 1)
            throw std::invalid_argument("Check costs and locks");
        total += c(i);
        if (z(i) > 0) required += c(i);
    }
    const int B = static_cast<int>(std::min<int64_t>(cap, total));
    if (B < required || (int64_t(n)+1)*(int64_t(B)+1) > 12000000)
        throw std::invalid_argument("Check required and available capacities");
    const int H = B + 1;
    const double neg = -std::numeric_limits<double>::infinity();
    Buf<double> scores({2, n});
    Buf<bool> mask(n);
    auto out = scores.mutable_unchecked<2>();
    auto on = mask.mutable_unchecked<1>();
    {
        py::gil_scoped_release release;
        std::vector<double> prefix((n+1)*H, 0), suffix(H, 0);
        // F(i,b) is the best feasible value strictly before i at capacity b.
        for (int i = 0; i < n; ++i) {
            double *left = prefix.data() + i*H;
            double *dest = left + H;
            const int w = c(i);
            const double v = x(i);
            if (z(i) > 0) std::fill_n(dest, H, neg);
            else std::copy_n(left, H, dest);
            if (z(i) < 0) continue;
            for (int b = w; b <= B; ++b)
                dest[b] = std::max(dest[b], left[b-w]+v);
        }
        int trace = B;
        for (int i = n-1; i >= 0; --i) {
            const int w = c(i);
            const double v = x(i);
            const double *left = prefix.data() + i*H;
            on(i) = z(i) > 0 || (!z(i) && trace >= w && left[trace-w] + v > left[trace]);
            if (on(i)) trace -= w;
            double yes = neg, no = neg;
            if (z(i) <= 0) {
                for (int b = 0; b <= B; ++b)
                    no = std::max(no, left[b] + suffix[B-b]);
            }
            if (z(i) >= 0) {
                for (int b = w; b <= B; ++b)
                    yes = std::max(yes, left[b-w] + suffix[B-b]);
                yes += v;
            }
            out(0,i) = no;
            out(1,i) = yes;
            if (z(i) < 0) continue;
            if (!z(i)) {
                for (int b = B; b >= w; --b)
                    suffix[b] = std::max(suffix[b], suffix[b-w]+v);
            } else {
                for (int b = B; b >= w; --b) suffix[b] = suffix[b-w]+v;
                std::fill_n(suffix.data(), w, neg);
            }
        }
    }
    return py::make_tuple(scores, mask);
}

PYBIND11_MODULE(_sole_limits, m) { m.def("both", &both); }
