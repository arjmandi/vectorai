// Outward-rounded integer enclosures for a fixed attractive two-state chain.
// No fast-math. All multiplications of floating inputs are by binary powers.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template <class T> using Vec = py::array_t<T, py::array::c_style | py::array::forcecast>;
using U = uint64_t;
using Wide = __uint128_t;
constexpr U unit = U(1) << 54;
constexpr int bins = 65536;
constexpr int share_bits = 73;
constexpr Wide share_unit = Wide(1) << share_bits;
struct Interval {
    U lo = 0, hi = 0;
    void advance(double p, double q) {
        const U a = U(p * unit), b = U(q * unit);
        const U c = U(std::ceil(p * unit)), d = U(std::ceil(q * unit));
        lo = a + U((Wide(b - a) * lo) >> 54);
        hi = c + U((Wide(d - c) * hi + unit - 1) >> 54);
    }
};
py::tuple run(Vec<double> x, Vec<double> y) {
    auto p = x.unchecked<2>(), q = y.unchecked<2>();
    if (p.shape(0) < 1 || p.shape(0) > 4000000 ||
        p.shape(1) < 1 || p.shape(1) > 256 || x.size() > 20000000 ||
        p.shape(0) != q.shape(0) || p.shape(1) != q.shape(1))
        throw std::invalid_argument("Check layout of Markov observations");
    const int n = p.shape(0), d = p.shape(1);
    Vec<U> low(n), high(n), hidden(n+1), mass(n);
    auto a = low.mutable_unchecked<1>(), b = high.mutable_unchecked<1>();
    auto s = hidden.mutable_unchecked<1>(), m = mass.mutable_unchecked<1>();
    U largest = 0;
    int shift = 0;
    {
        py::gil_scoped_release release;
        std::vector<Wide> lower(n, 0), upper(n, 0);
        std::vector<int> counts(bins+1);
        for (int i=0; i<n; ++i) {
            m(i) = 0;
            s(i+1) = std::numeric_limits<U>::max();
        }
        s(0) = 0;
        for (int j=0; j<d; ++j) {
            std::fill(counts.begin(), counts.end(), 0);
            Interval z;
            Wide sumlo = 0, sumhi = 0;
            for (int i=0; i<n; ++i) {
                double u = p(i,j), v = q(i,j);
                if (!(u >= 0. && u <= v && v <= 1.))
                    throw std::invalid_argument("Need 0 <= p <= q <= 1");
                int key = int(u*bins);
                largest = std::max(largest, U(std::ceil(u*bins)));
                m(i) += key;
                ++counts[key];
                z.advance(u,v);
                sumlo += z.lo;
                sumhi += z.hi;
            }
            if (!sumlo)
                throw std::invalid_argument("No positive lower bound for expected topic count");
            int h = 0;
            U total = 0;
            for (int key=0; key<=bins; ++key) {
                for (int k=0; k<counts[key]; ++k) {
                    total += key;
                    ++h;
                    s(h) = std::min(s(h), total);
                }
            }
            z = Interval();
            for (int i=0; i<n; ++i) {
                z.advance(p(i,j),q(i,j));
                // cap at one before adding topics, so that even a coarse enclosure fits
                lower[i] += (share_unit*z.lo)/sumhi;
                upper[i] += std::min(share_unit, (share_unit*z.hi+sumlo-1)/sumlo);
            }
        }
        Wide peak = *std::max_element(upper.begin(),upper.end());
        while (peak > std::numeric_limits<U>::max()) {
            peak = (peak + 1) >> 1;
            ++shift;
        }
        for (int i=0; i<n; ++i) {
            a(i) = U(lower[i] >> shift);
            b(i) = U((upper[i] + (Wide(1)<<shift) - 1) >> shift);
        }
    }
    return py::make_tuple(low,high,share_bits-shift,hidden,mass,largest);
}
}
PYBIND11_MODULE(_claim_integer,m) {
    m.def("chain", &run);
}
