// Upper bounds for all prefixes of a single adaptive path. No possible reply is an input.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace {
template <class T>
using In = py::array_t<T, py::array::c_style | py::array::forcecast>;

void need(bool x) {
  if (!x) throw std::invalid_argument("Invalid adaptive frontier");
}

py::array_t<double> limits(In<double> p, In<double> w, In<double> missing,
                           In<double> paid, In<int> next, In<double> offer, int method) {
  need(p.ndim() == 2 && p.shape(0) <= 10000000 && p.shape(1) >= 1 && p.shape(1) <= 8);
  int n = int(p.shape(0)), k = int(p.shape(1));
  for (auto *x : {&paid, &w})
    need(x->ndim() == 2 && x->shape(0) == n && x->shape(1) == k);
  for (auto *x : {&offer, &missing}) need(x->ndim() == 1 && x->shape(0) == n);
  need(next.ndim() == 1 && next.shape(0) == n && method >= 0 && method < 4);
  auto out = py::array_t<double>({n, k});
  auto a = out.mutable_unchecked<2>();
  auto prob = p.unchecked<2>(), weight = w.unchecked<2>(), credit = paid.unchecked<2>();
  auto col = next.unchecked<1>();
  auto price = offer.unchecked<1>(), residual = missing.unchecked<1>();
  py::gil_scoped_release release;
  for (int i = 0; i < n; ++i) {
    int m = 0;
    double mass[7], value[7], base = residual(i), mx = 0., best = 0.;
    need(base >= 0. && base <= 1. && col(i) >= 0 && col(i) < k && credit(i, col(i)) == 0.);
    need(std::isfinite(price(i)) && price(i) > 0.);
    for (int j = 0; j < k; ++j) {
      double q = prob(i, j), t = weight(i, j), c = credit(i, j);
      need(q > 1.e-200 && q <= 1. && t >= 1. && t <= 1.e6 && c >= 0. && c < 1.e100);
      base += c;
      a(i, j) = 0.;
      if (j != col(i) && c == 0.) {
        mass[m] = q;
        value[m++] = q * t;
        mx = std::max(mx, t);
        best = std::max(best, q * t);
      }
    }
    const int d = k - 1 - m;
    a(i, 0) = price(i);
    // Exact powers of two. Allow for positive sums and rounding in both kernels.
    auto scale = [d](int step) {
      return std::ldexp(1. + 1.e-12, -2 * (d + step - 1));
    };
    if (method == 3) {
      double dp[128] = {};
      int all = (1 << m) - 1;
      dp[all] = price(i);
      for (int mask = all; mask > 0; --mask) {
        const int step = m - __builtin_popcount(mask) + 1;
        double den = base;
        for (int r = mask; r; r &= r - 1) den += mass[__builtin_ctz(r)];
        double factor = scale(step) / den;
        for (int r = mask; r; r &= r - 1) {
          const int j = __builtin_ctz(r);
          const double path = std::min(dp[mask], factor * value[j]);
          double &to = dp[mask ^ (1 << j)];
          to = std::max(to, path);
          a(i, step) = std::max(a(i, step), path);
        }
      }
    } else {
      if (method == 2) std::sort(mass, mass + m);
      for (int step = 1; step <= m; ++step) {
        double top = mx;
        if (method == 2) {
          double den = base;
          for (int r = 0; r <= m - step; ++r) den += mass[r];
          top = std::min(top, best / den);
        }
        a(i, step) = method == 0 ? price(i) : std::min(a(i, step - 1), scale(step) * top);
      }
    }
    for (int step = 1; step <= m; ++step)
      need(a(i, step) > 0. && a(i, step) <= a(i, step - 1));
  }
  return out;
}

// Ties by question, then column. Include only exposed cells above the cutoff.
py::array_t<bool> commit(In<double> limits, int budget) {
  need(limits.ndim() == 2 && limits.shape(0) <= 10000000 &&
       limits.shape(1) >= 1 && limits.shape(1) <= 8 && budget >= 0);
  const int n = int(limits.shape(0)), k = int(limits.shape(1));
  auto out = py::array_t<bool>(n);
  bool *send = out.mutable_data();
  const double *v = limits.data();
  py::gil_scoped_release release;
  std::vector<int> active;
  active.reserve(n*k);
  for (int i = 0; i < n; ++i) {
    send[i] = false;
    for (int j = i*k; j < (i+1)*k; ++j) {
      need(std::isfinite(v[j]) && v[j] >= 0. && (j == i*k || v[j] <= v[j-1]));
      if (v[j] > 0.) active.push_back(j);
    }
  }
  const int r = std::min(budget, int(active.size()));
  if (r > 0 && r < int(active.size()))
    std::nth_element(active.begin(), active.begin() + r, active.end(), [v](int a, int b) {
      return v[a] == v[b] ? a < b : v[a] > v[b];
    });
  for (int l = 0; l < r; ++l) {
    int j = active[l];
    if (j % k == 0) send[j/k] = true;
  }
  return out;
}
}  // namespace

PYBIND11_MODULE(_amaranth, m) {
  m.def("limits", &limits);
  m.def("commit", &commit);
}
