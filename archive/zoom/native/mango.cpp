// Conditional interval probabilities and positional utilities for a pair of
// forecasts. No text, examples or grades enter this function.
#include <algorithm>
#include <array>
#include <cmath>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
constexpr int B = 30, K = 3, CHOICES = 10;
using Triple = std::array<double, K>;
template <class T>
using Input = py::array_t<T, py::array::c_style | py::array::forcecast>;

void need(bool valid) {
  if (!valid)
    throw std::invalid_argument("Invalid forecast");
}

struct Span {
  int a, b;
  Triple p{}, u{};
};

void compute(int n, const double *x, const double *y, int a, int b,
             double *out) {
  need(n > 0 && n <= 384 && a >= 0 && b > a && b <= 384);
  std::vector<Span> spans;
  spans.reserve(n * B + 1);
  Triple peak = {-INFINITY, -INFINITY, -INFINITY};
  int other = -1;
  for (int i = 0; i < n; ++i) {
    for (int j = i; j < std::min(n, i + B); ++j) {
      double f = x[2 * i] + x[2 * j + 1];
      double g = y[2 * i] + y[2 * j + 1];
      need(std::isfinite(f) && std::isfinite(g));
      Triple score = {f, g, .5 * (f + g)};
      for (int r = 0; r < K; ++r)
        peak[r] = std::max(peak[r], score[r]);
      if (i == a && j + 1 == b)
        other = static_cast<int>(spans.size());
      spans.push_back({i, j + 1, score, {}});
    }
  }
  Triple total{};
  for (auto &z : spans) {
    for (int r = 0; r < K; ++r) {
      z.p[r] = std::exp(z.p[r] - peak[r]);
      total[r] += z.p[r];
    }
  }
  // length-major difference arrays. The accumulation over positions can be
  // vectorized without changing the order of addition within each position.
  const int w = n + 1;
  const int cap = std::min(n, B);
  std::vector<double> mass(w * cap), values(w * cap);
  for (int r = 0; r < K; ++r) {
    std::fill(mass.begin(), mass.end(), 0.);
    std::fill(values.begin(), values.end(), 0.);
    for (auto &z : spans) {
      z.p[r] /= total[r];
      int off = (z.b - z.a - 1) * w;
      mass[off + z.a] += z.p[r];
      mass[off + z.b] -= z.p[r];
    }
    for (int l = 1; l <= cap; ++l) {
      double *m = mass.data() + (l - 1) * w;
      for (int t = 1; t < n; ++t)
        m[t] += m[t - 1];
      for (int k = 1; k <= cap; ++k) {
        double scale = 2. / (l + k);
        double *p = values.data() + (k - 1) * w + 1;
        for (int t = 0; t < n; ++t)
          p[t] += scale * m[t];
      }
    }
    for (int k = 1; k <= cap; ++k) {
      double *p = values.data() + (k - 1) * w;
      for (int t = 1; t <= n; ++t)
        p[t] += p[t - 1];
    }
    for (auto &z : spans) {
      int off = (z.b - z.a - 1) * w;
      z.u[r] = values[off + z.b] - values[off + z.a];
    }
  }
  std::array<int, CHOICES> index{};
  int m = static_cast<int>(spans.size());
  for (int r = 0; r < K; ++r) {
    for (int i = 1; i < m; ++i) {
      if (spans[i].p[r] > spans[index[r]].p[r])
        index[r] = i;
      if (spans[i].u[r] > spans[index[3 + r]].u[r])
        index[3 + r] = i;
    }
  }
  const double best_a = spans[index[3]].u[0], best_b = spans[index[4]].u[1];
  Triple best = {-INFINITY, -INFINITY, -INFINITY};
  for (int i = 0; i < m; ++i) {
    double x0 = spans[i].u[0], y0 = spans[i].u[1];
    Triple scores = {.5 * (x0 + y0), std::min(x0, y0),
                     std::min(x0 - best_a, y0 - best_b)};
    for (int r = 0; r < K; ++r)
      if (scores[r] > best[r]) {
        best[r] = scores[r];
        index[6 + r] = i;
      }
  }
  if (other < 0) {
    Span extra{a, b};
    for (auto &z : spans) {
      double weight = 2. * std::max(0, std::min(b, z.b) - std::max(a, z.a)) /
                      (b - a + z.b - z.a);
      for (int r = 0; r < K; ++r)
        extra.u[r] += weight * z.p[r];
    }
    other = m;
    spans.push_back(extra);
  }
  index[9] = other;
  for (int i : index) {
    auto &s = spans[i];
    *out++ = s.a;
    *out++ = s.b;
    for (double p : s.p)
      *out++ = p;
    for (double v : s.u) {
      need(v > -1.e-9 && v < 1. + 1.e-9);
      *out++ = std::clamp(v, 0., 1.);
    }
  }
}

py::array_t<double> decode(Input<double> x, Input<double> y, Input<int> ptr,
                           Input<int> extra) {
  need(x.ndim() == 2 && y.ndim() == 2 && x.shape(1) == 2 && y.shape(1) == 2 &&
       x.shape(0) == y.shape(0));
  need(ptr.ndim() == 1 && ptr.size() > 1 && ptr.at(0) == 0 &&
       ptr.at(ptr.size() - 1) == x.shape(0));
  int n = static_cast<int>(ptr.size()) - 1;
  need(extra.ndim() == 2 && extra.shape(0) == n && extra.shape(1) == 2);
  py::array_t<double> result({n, CHOICES, 8});
  auto *out = result.mutable_data();
  auto *p = ptr.data();
  auto *e = extra.data();
  auto *s = x.data();
  auto *t = y.data();
  for (int i = 0; i < n; ++i)
    need(p[i] >= 0 && p[i] < p[i + 1] && p[i + 1] <= x.shape(0));
  py::gil_scoped_release release;
  for (int i = 0; i < n; ++i)
    compute(p[i + 1] - p[i], s + 2 * p[i], t + 2 * p[i], e[2 * i], e[2 * i + 1],
            out + i * CHOICES * 8);
  return result;
}
} // namespace
PYBIND11_MODULE(_mango, m) { m.def("decode", &decode); }
