// Posterior mass and wordpiece overlap of the actual paid answer.
// No extra network, source annotation or question group is available here.
#include <algorithm>
#include <array>
#include <cmath>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>

namespace py = pybind11;
namespace {
template <class T>
using Input = py::array_t<T, py::array::c_style | py::array::forcecast>;

void need(bool valid) {
  if (!valid)
    throw std::invalid_argument("Check purchased answer coordinates");
}

py::array_t<double> risk(Input<int> ptr, Input<float> points,
                         Input<double> guesses) {
  const int n = int(ptr.size()) - 1;
  need(ptr.ndim() == 1 && n > 0 && ptr.at(0) == 0 &&
       ptr.at(n) == points.shape(0));
  need(points.ndim() == 2 && points.shape(1) == 2 && guesses.ndim() == 2 &&
       guesses.shape(0) == n && guesses.shape(1) == 6);
  auto y = points.unchecked<2>();
  auto a = guesses.unchecked<2>();
  auto z = py::array_t<double>({n, 6});
  auto v = z.mutable_unchecked<2>();
  const int *p = ptr.data();
  const double rates[] = {1.25, 1., .5};
  py::gil_scoped_release release;
  for (int i = 0; i < n; ++i) {
    int u = p[i] + 1, m = p[i + 1] - u;
    need(u > 0 && m > 0 && m <= 384 && p[i + 1] <= y.shape(0));
    const int s = int(a(i, 1)), t = int(a(i, 2));
    need(s >= 0 && t <= m && t > s && t - s <= 30 &&
         a(i, 1) == s && a(i, 2) == t);
    auto signal = [&](int j, int k) {
      return double(y(u + j, 0) + y(u + k - 1, 1));
    };
    const double best = signal(s, t);
    need(std::isfinite(best) && std::abs(best - a(i, 3)) <= 1.e-6);
    std::array<double, 3> mass{}, utility{};
    for (int j = 0; j < m; ++j) {
      for (int k = j + 1; k <= std::min(m, j + 30); ++k) {
        const double difference = signal(j, k) - best;
        need(difference <= 0. && std::isfinite(difference));
        const double overlap = 2. * std::max(0, std::min(k, t) - std::max(j, s))
                               / (t - s + k - j);
        for (int r = 0; r < 3; ++r) {
          const double prob = std::exp(difference * rates[r]);
          mass[r] += prob;
          utility[r] += prob * overlap;
        }
      }
    }
    for (int r = 0; r < 3; ++r) {
      need(mass[r] >= 1. && utility[r] <= mass[r]);
      v(i, r) = 1. / mass[r];
      v(i, r + 3) = utility[r] / mass[r];
    }
  }
  return z;
}
} // namespace
PYBIND11_MODULE(_mint, m) { m.def("risk", &risk); }
