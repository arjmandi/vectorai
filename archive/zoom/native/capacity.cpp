// Changes to a weighted prefix after resampling. Input has no row IDs or answer text.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <pybind11/numpy.h>
#include <stdexcept>

namespace py = pybind11;
template<class T> using In = py::array_t<T, py::array::c_style | py::array::forcecast>;

static void check(bool valid) {
    if (!valid)
        throw std::invalid_argument("Invalid prefix, multiplicity or score adjustment");
}

static py::array_t<double> shift(const In<int32_t>& blocks, const In<double>& change,
                                 const In<int32_t>& weight, const In<int32_t>& steps,
                                 int cut) {
    const auto id = blocks.unchecked<1>();
    const auto x = change.unchecked<2>();
    const auto w = weight.unchecked<2>();
    const auto s = steps.unchecked<1>();
    const auto size = id.shape(0);
    const auto draws = w.shape(0);
    check(size > 0 && size <= 8000000 && 0 <= cut && cut <= size && draws > 0 &&
          s.shape(0) == draws && x.shape(0) == size && x.shape(1) == 4 && w.shape(1) > 0);
    for (py::ssize_t k = 0; k < size; k++) {
        check(id(k) >= 0 && id(k) < w.shape(1));
        for (int j = 0; j < 4; j++)
            check(std::abs(x(k, j)) <= 1.);
    }
    py::array_t<double> out({draws, py::ssize_t(4)});
    auto u = out.mutable_unchecked<2>();
    for (py::ssize_t d = 0; d < draws; d++) {
        for (py::ssize_t j = 0; j < w.shape(1); j++)
            check(w(d, j) >= 0);
        const int sign = s(d) >= 0 ? 1 : -1;
        int64_t rest = int64_t(sign) * s(d);
        int k = sign > 0 ? cut : cut - 1;
        double total[4]{};
        while (rest > 0) {
            check(k >= 0 && k < size);
            const auto used = std::min<int64_t>(rest, w(d, id(k)));
            for (int j = 0; j < 4; j++)
                total[j] += (sign * used) * x(k, j);
            rest -= used;
            k += sign;
        }
        for (int j = 0; j < 4; j++)
            u(d, j) = total[j];
    }
    return out;
}

PYBIND11_MODULE(_capacity, m) { m.def("shift", &shift); }
