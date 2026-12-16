// Compare every possible first read. Inputs contain predicted response laws only.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Vec = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Byte = py::array_t<unsigned char>;
using Index = py::ssize_t;

static void require(bool test) {
    if (!test) throw std::invalid_argument("Check the two-stage calculation");
}

static py::tuple calculate(Vec p, Vec weight, Vec base, Vec yes, Vec no, Vec fee, int mode) {
    require(p.ndim() == 2 && weight.ndim() == 2 && base.ndim() == 1 &&
            yes.ndim() == 3 && no.ndim() == 3 && fee.ndim() == 1);
    const Index n = p.shape(0), h = yes.shape(2), levels = fee.shape(0);
    require(n > 0 && n <= 2000000 && p.shape(1) == 8 && levels >= 1 && levels <= 128 &&
            n * levels <= 4000000 && h >= 1 && h <= 15 && no.shape(2) == h &&
            weight.shape(0) == n && weight.shape(1) == 8 && base.shape(0) == n &&
            yes.shape(0) == n && yes.shape(1) == 8 && no.shape(0) == n && no.shape(1) == 8);
    // mode 0 tries every candidate, mode 1 only the most probable one,
    // mode 2 requires that first purchase.
    require(0 <= mode && mode <= 2);
    for (Index j = 0; j < levels; ++j)
        require(std::isfinite(fee.data()[j]) && fee.data()[j] >= 0);
    Vec value({levels, n});
    Byte first({levels, n}), plan({levels, n, h});
    const double* prices = fee.data();
    double* out = value.mutable_data();
    unsigned char* choice = first.mutable_data();
    unsigned char* cont = plan.mutable_data();
    py::gil_scoped_release release;
    for (Index i = 0; i < n; ++i) {
        const double* prior = p.data() + i * 8;
        const double* w = weight.data() + i * 8;
        const double* y = yes.data() + i * 8 * h;
        const double* b = no.data() + i * 8 * h;
        double q[8 * 15];
        double total = 0;
        for (int a = 0; a < 8; ++a) {
            require(std::isfinite(prior[a]) && prior[a] >= 0 && prior[a] <= 1 &&
                    std::isfinite(w[a]) && w[a] >= 0);
            total += prior[a];
            double sy = 0., sb = 0.;
            for (int z = 0; z < h; ++z) {
                int k = a * h + z;
                require(y[k] >= 0 && b[k] >= 0);
                sy += y[k];
                sb += b[k];
                q[k] = prior[a] * y[k] + (1 - prior[a]) * b[k];
            }
            require(std::abs(sy - 1.) < 1e-12 && std::abs(sb - 1.) < 1e-12);
        }
        require(std::abs(total - 1.) < 1e-12 && std::isfinite(base.data()[i]) && base.data()[i] >= 0.);
        int start = mode == 0 ? 0 : int(std::max_element(prior, prior + 8) - prior);
        int end = mode == 0 ? 8 : start + 1;
        double best[128];
        unsigned char leader[128];
        for (int r = 0; r < levels; ++r) {
            best[r] = mode == 2 ? -INFINITY : base.data()[i];
            leader[r] = 8;
        }
        for (int a = start; a < end; ++a) {
            double gain[128];
            for (int r = 0; r < levels; ++r) gain[r] = w[a] - prices[r];
            for (int j = 0; j < 8; ++j) {
                if (a == j || w[j] == 0.) continue;
                for (int z = 0; z < h; ++z) {
                    const int k = a * h + z;
                    const double mass = w[j] * b[k];
                    const double chance = q[k];
                    for (int r = 0; r < levels; ++r)
                        gain[r] += std::max(mass - prices[r] * chance, 0.);
                }
            }
            for (int r = 0; r < levels; ++r) {
                // A zero price makes every first choice equally good.
                if (prices[r] == 0.) {
                    gain[r] = 0.;
                    for (int j = 0; j < 8; ++j) gain[r] += w[j];
                }
                if (gain[r] > best[r]) {
                    best[r] = gain[r];
                    leader[r] = (unsigned char)a;
                }
            }
        }
        for (int r = 0; r < levels; ++r) {
            const Index id = r * n + i;
            const int a = leader[r];
            out[id] = best[r];
            choice[id] = leader[r];
            for (int z = 0; z < h; ++z) {
                unsigned char bits = 0;
                if (a != 8) {
                    const int k = a * h + z;
                    const double price = prices[r] * q[k];
                    for (int j = 0; j < 8; ++j)
                        if (j != a && w[j] * b[k] > price) bits |= 1U << j;
                }
                cont[id * h + z] = bits;
            }
        }
    }
    py::gil_scoped_acquire acquire;
    return py::make_tuple(value, first, plan);
}

PYBIND11_MODULE(_lantern, m) {
    m.def("calculate", &calculate);
}
