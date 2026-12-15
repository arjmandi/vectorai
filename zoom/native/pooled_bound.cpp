// An all-price loss certificate. The model uses double precision.
// Keep the original attainable vertices. Interpolation only computes the bound.
#include <algorithm>
#include <cmath>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>
namespace py = pybind11;
using Vec = py::array_t<double, py::array::c_style>;
using Ids = py::array_t<int, py::array::c_style>;
static py::tuple calculate(Vec cost, Vec value, Vec credit) {
    if (cost.ndim() != 1 || value.ndim() != 1 || credit.ndim() != 1 ||
        value.size() != cost.size() + 1 || cost.size() != credit.size() || !cost.size() ||
        cost.size() > 1000000)
        throw std::invalid_argument("Check profile shape");
    const double *v = value.data();
    const int n = cost.size();
    if (v[0] != 0.0)
        throw std::invalid_argument("The empty value should vanish");
    std::vector<double> c(n + 1, 0.), x(n + 1, 0.);
    std::vector<int> hull(n + 1);
    int h = 1;
    double last = INFINITY;
    for (int i = 1; i <= n; ++i) {
        c[i] = c[i - 1] + cost.data()[i - 1];
        x[i] = x[i - 1] + credit.data()[i - 1];
        const double rate = credit.data()[i - 1] / cost.data()[i - 1];
        if (!(c[i] > c[i - 1]) || !std::isfinite(c[i]) || !std::isfinite(x[i]) ||
            !std::isfinite(v[i]) || !(rate >= 0.) || rate > last || v[i] < v[i - 1] - 1e-10 ||
            x[i] + 1e-9 < v[i])
            throw std::invalid_argument("Expected ordered admissible credits");
        last = rate;
        while (h >= 2) {
            int a = hull[h - 2], b = hull[h - 1];
            if ((v[b] - v[a]) * (c[i] - c[b]) > (v[i] - v[b]) * (c[b] - c[a]))
                break;
            --h;
        }
        hull[h++] = i;
    }
    Ids cuts(h);
    Vec slopes(h - 1);
    std::copy_n(hull.data(), h, cuts.mutable_data());
    double maximum = 0., witness = 0.;
    int source = 0;
    for (int j = 1; j < h; ++j) {
        int a = hull[j - 1], b = hull[j];
        const double p = (v[b] - v[a]) / (c[b] - c[a]);
        slopes.mutable_data()[j - 1] = p;
        for (int i = a + 1; i <= b; ++i) {
            const double gap = x[i] - v[a] - p * (c[i] - c[a]);
            if (gap > maximum) {
                maximum = gap;
                witness = p;
                source = i;
            }
        }
    }
    return py::make_tuple(maximum, cuts, slopes, witness, source);
}
PYBIND11_MODULE(_pooled_bound, m) { m.def("calculate", &calculate); }
