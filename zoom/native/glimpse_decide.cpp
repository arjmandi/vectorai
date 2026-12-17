// Cost the actual centering, per-request normalization and stopping margin.
#include <algorithm>
#include <array>
#include <cmath>
#include <pybind11/numpy.h>
#include <stdexcept>
namespace py = pybind11;
namespace {
using D = py::array_t<double, py::array::c_style>;
using V = std::array<double, 58>;
void require(bool b) {
  if (!b)
    throw std::invalid_argument("Check features and coefficients");
}

py::tuple rule(const D &x, const D &coef, int j) {
  require(x.ndim() == 2 && x.shape(0) >= 2 && x.shape(0) <= 4096 &&
          x.shape(1) >= 1 && x.shape(1) <= 58 && j >= 0 && j < 5);
  const int n = x.shape(0), d = x.shape(1);
  int a = 0;
  if (d != 1) {
    require(coef.ndim() == 3 && coef.shape(0) == 5 && coef.shape(1) == 2 &&
            (coef.shape(2) == d || (d == 22 && coef.shape(2) == 21)));
    a = d - int(coef.shape(2));
  }
  V mean{}, sd{}, w{};
  for (int i = 0; i < n; ++i) {
    const double *s = x.data(i);
    for (int k = a; k < d; ++k)
      mean[k] += s[k];
  }
  for (int k = a; k < d; ++k)
    mean[k] /= n;
  for (int i = 0; i < n; ++i) {
    const double *s = x.data(i);
    for (int k = a; k < d; ++k) {
      double z = s[k] - mean[k];
      sd[k] += z * z;
    }
  }
  for (int k = a; k < d; ++k) {
    sd[k] = std::max(1.e-6, std::sqrt(sd[k] / n));
    if (d != 1)
      w[k] = coef.data(j, 0)[k - a] + coef.data(j, 1)[k - a] / sd[k];
  }
  double best = -INFINITY, next = -INFINITY;
  int winner = -1;
  for (int i = 0; i < n; ++i) {
    const double *s = x.data(i);
    double q = 0.;
    if (d == 1)
      q = *s;
    else
      for (int k = a; k < d; ++k)
        q += (s[k] - mean[k]) * w[k];
    require(std::isfinite(q));
    if (q > best) {
      next = best;
      best = q;
      winner = i;
    } else if (q > next)
      next = q;
  }
  return py::make_tuple(winner + 1, (best - next) / (d == 1 ? sd[0] : 1.));
}
} // namespace
PYBIND11_MODULE(_glimpse_decide, m) { m.def("rule", &rule); }
