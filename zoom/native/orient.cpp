// Read one variable-attention record per chapter. The active loop never opens
// a missing vector projection. Only a source address or a set of survivors
// leaves it.
#include <algorithm>
#include <array>
#include <cmath>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
constexpr int N = 384, D = 24, R = 6, W = 1 + R * N + D * R + D * (D + 1) / 2;
constexpr double slack = 2.e-11;
using F = py::array_t<double, py::array::c_style>;
using I = py::array_t<int, py::array::c_style>;
using B = py::array_t<bool, py::array::c_style>;
using Weights = std::array<double, D>;
constexpr int M = 19;

// k! / ((k+j)! j!) for the power series of I_k.
const auto &factors() {
  static const std::array<Weights, M + 1> values = []() {
    std::array<Weights, M + 1> f;
    f[0].fill(1.);
    for (int j = 1; j <= M; ++j)
      for (int k = 0; k < D; ++k)
        f[j][k] = f[j - 1][k] / (j * (k + j));
    return f;
  }();
  return values;
}

Weights coeff(double x) {
  const auto &f = factors();
  Weights beta = f[M];
  const double y = x * x * .25;
  for (int j = M - 1; j >= 0; --j)
    for (int k = 0; k < D; ++k)
      beta[k] = f[j][k] + y * beta[k];
  double initial = std::exp(-std::abs(x));
  beta[0] *= initial;
  for (int k = 1; k < D; ++k) {
    initial *= x * .5 / k;
    beta[k] *= 2 * initial;
  }
  return beta;
}

double dot(const double *x, const double *y) {
  double p[8] = {};
  for (int j = 0; j < N; j += 8)
    for (int k = 0; k < 8; ++k)
      p[k] += x[j + k] * y[j + k];
  double a = 0;
  for (double z : p)
    a += z;
  return a;
}

struct Item {
  double a[R], left[R];
  const double *basis;
  double lens, tail, sum = 0, partial = 0, lo = -1, hi = 1;
  bool live = true;

  Item(const double *record, double t) : basis(record + 1) {
    const auto w = coeff((t - 2) * record[0]);
    const double *mat = basis + R * N;
    std::fill_n(a, R, 0.);
    double mass = 0.;
    for (int k = 0; k < D; ++k) {
      mass += std::abs(w[k]);
      for (int j = 0; j < R; ++j)
        a[j] += w[k] * mat[k * R + j];
    }
    tail = std::max(0., 1 - mass) + slack;
    const double *g = mat + D * R;
    double residual = 0;
    for (int i = 0; i < D; ++i) {
      double row = *g++ * w[i];
      for (int j = i + 1; j < D; ++j)
        row += 2 * (*g++) * w[j];
      residual += row * w[i];
    }
    double sq = std::max(0., residual);
    for (int j = R - 1; j >= 0; --j) {
      left[j] = sq;
      sq += a[j] * a[j];
    }
    lens = std::sqrt(sq);
  }

  void advance(const double *z, int k, bool bound) {
    const double value = dot(z, basis + k * N);
    sum += value * a[k];
    partial += value * value;
    if (!bound || lens <= tail)
      return;
    double r =
        (std::sqrt(left[k] * std::max(0., 1 - partial)) + 2 * tail) / lens +
        slack;
    lo = std::max(lo, sum / lens - r);
    hi = std::min(hi, sum / lens + r);
    if (lo > hi + 1e-12 || !std::isfinite(lo) || !std::isfinite(hi))
      throw std::runtime_error("Inconsistent angular interval");
  }
};

void inputs(const F &t, const F &z, const F &table, int width) {
  if (t.ndim() != 1 || z.ndim() != 2 || z.shape(1) != N ||
      t.size() != z.shape(0) || table.ndim() != 2 || table.shape(0) < 2 ||
      table.shape(1) != width || !t.size() || z.size() > 50000000 ||
      table.size() > 30000000 || table.shape(0) * t.size() > 30000000)
    throw std::invalid_argument("Check record, setting and query dimensions");
  for (int i = 0; i < t.size(); ++i) {
    double v = t.data()[i], a = dot(z.data(i), z.data(i));
    if (!(v >= 0 && v <= 4 && std::abs(a - 1) < 2e-10))
      throw std::invalid_argument("Check query norm or setting");
  }
}

py::tuple run(const F &t, const F &z, const F &table, bool adaptive) {
  inputs(t, z, table, W);
  const int count = t.size(), n = table.shape(0);
  for (int j = 0; j < n; ++j)
    if (!(table.data(j)[0] >= 0 && table.data(j)[0] <= 3))
      throw std::invalid_argument("Check chapter range");
  B live({count, n});
  I bill({count, 2});
  F scores({count, n});
  std::vector<Item> items;
  items.reserve(n);
  for (int q = 0; q < count; ++q) {
    items.clear();
    for (int j = 0; j < n; ++j)
      items.emplace_back(table.data(j), t.data()[q]);
    const double *query = z.data(q);
    int reads = 0, depth = 0;
    for (int k = 0; k < R; ++k) {
      ++depth;
      double low = -1;
      for (auto &obj : items) {
        if (!obj.live)
          continue;
        obj.advance(query, k, adaptive || k == R - 1);
        ++reads;
        low = std::max(low, obj.lo);
      }
      if (adaptive || k == R - 1) {
        int left = 0;
        for (auto &obj : items) {
          if (obj.hi < low)
            obj.live = false;
          left += obj.live;
        }
        if (!left)
          throw std::runtime_error("No survivor");
        if (left == 1)
          break;
      }
    }
    for (int j = 0; j < n; ++j) {
      const auto &v = items[j];
      live.mutable_data(q)[j] = v.live;
      scores.mutable_data(q)[j] = v.sum / std::max(v.lens, 1e-250);
    }
    bill.mutable_data(q)[0] = reads;
    bill.mutable_data(q)[1] = depth;
  }
  return py::make_tuple(live, bill, scores);
}

// Strong direct control. Coefficients already contain the Chebyshev transform
// of the sampled functions. Evaluating a point requires no matrix solver.
template <int K, bool bounded>
py::tuple sampled(const F &t, const F &z, const F &table) {
  inputs(t, z, table, K * N + int(bounded));
  const int count = t.size(), n = table.shape(0);
  F score({count, n});
  B mask({count, n});
  double c[K + 1], result[N];
  std::vector<double> high(n);
  for (int i = 0; i < count; ++i) {
    c[0] = 1.;
    c[1] = t.data()[i] / 2. - 1;
    for (int k = 2; k <= K; ++k)
      c[k] = 2 * c[1] * c[k - 1] - c[k - 2];
    double best = -1.;
    for (int j = 0; j < n; ++j) {
      const double *row = table.data(j);
      std::copy_n(row, N, result);
      for (int k = 1; k < K; ++k)
        for (int l = 0; l < N; ++l)
          result[l] += row[N * k + l] * c[k];
      const double len = std::sqrt(dot(result, result));
      const double a = dot(z.data(i), result) / std::max(1e-250, len);
      score.mutable_data(i)[j] = a;
      if constexpr (bounded) {
        const double err = std::abs(c[K]) * row[N * K] + slack;
        const double radius = len > err ? 2 * err / len + slack : 2.;
        best = std::max(best, a - radius);
        high[j] = a + radius;
      } else {
        best = std::max(best, a);
        high[j] = a;
      }
    }
    for (int j = 0; j < n; ++j)
      mask.mutable_data(i)[j] = high[j] >= best;
  }
  return py::make_tuple(mask, score);
}

F cheb(const F &x) {
  if (x.ndim() != 1 || x.size() > 1000000)
    throw std::invalid_argument("Check coefficient requests");
  F out({int(x.size()), D});
  for (int j = 0; j < x.size(); ++j) {
    if (!(std::abs(x.data()[j]) <= 6))
      throw std::invalid_argument("Outside attention range");
    auto v = coeff(x.data()[j]);
    std::copy(v.begin(), v.end(), out.mutable_data(j));
  }
  return out;
}
} // namespace
PYBIND11_MODULE(_orient, m) {
  m.def("adaptive", &run);
  m.def("raw7", &sampled<7, true>);
  m.def("raw8", &sampled<8, true>);
  m.def("unit8", &sampled<8, false>);
  m.def("coeff", &cheb);
}
