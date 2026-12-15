// Exact additive utility for ordered prefixes, including rewards for whole
// packages.
#include <algorithm>
#include <cmath>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Vec = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Mask = py::array_t<int, py::array::c_style | py::array::forcecast>;

// Coordinates are indexed by decreasing marginal score. More remote addresses
// are removed last when backtracking an otherwise tied decision.
static py::tuple solve(const Mask &sets, const Vec &value, const Vec &price) {
  auto s = sets.unchecked<1>();
  auto v = value.unchecked<2>();
  auto w = price.unchecked<1>();
  const int m = int(w.shape(0)) - 1;
  if (m < 1 || m > 21 || s.shape(0) != v.shape(1) || w(0) != 0)
    throw std::invalid_argument("Check size, masks and price vector");
  const int N = 1 << m;
  for (int j = 0; j < m + 1; ++j)
    if (!std::isfinite(w(j)) || w(j) < 0)
      throw std::invalid_argument("Negative or invalid reward");
  for (int j = 0; j < s.shape(0); ++j)
    if (s(j) <= 0 || s(j) >= N)
      throw std::invalid_argument("Empty or invalid package");

  const auto n = v.shape(0);
  py::array_t<int> orders({n, py::ssize_t(m)});
  py::array_t<int> single({n, py::ssize_t(m + 1)});
  py::array_t<double> merit({n, py::ssize_t(m + 1)});
  py::array_t<double> maximum({n, py::ssize_t(m + 1)});
  auto o = orders.mutable_unchecked<2>();
  auto best = single.mutable_unchecked<2>();
  auto path = merit.mutable_unchecked<2>();
  auto hi = maximum.mutable_unchecked<2>();

  std::vector<double> f(N), d(N);
  std::vector<unsigned char> back(N), size(N);
  for (int b = 1; b < N; ++b)
    size[b] = size[b >> 1] + (b & 1);
  for (py::ssize_t i = 0; i < n; ++i) {
    std::fill(f.begin(), f.end(), 0.);
    for (int j = 0; j < s.shape(0); ++j) {
      if (!(std::isfinite(v(i, j))) || v(i, j) < 0)
        throw std::invalid_argument("Negative or invalid package weight");
      f[s(j)] += v(i, j);
    }
    // Subset zeta transform. f[B] now gives all the mass covered inside B.
    for (int step = 1; step < N; step <<= 1)
      for (int x = 0; x < N; x += step * 2)
        for (int a = x; a < x + step; ++a)
          f[a + step] += f[a];

    for (int k = 0; k <= m; ++k) {
      best(i, k) = 0;
      hi(i, k) = -1;
    }
    d[0] = 0;
    path(i, 0) = hi(i, 0) = 0;
    for (int b = 1; b < N; ++b) {
      const int k = size[b];
      if (f[b] > hi(i, k)) {
        best(i, k) = b;
        hi(i, k) = f[b];
      }
      double z = -1.;
      int a = 0;
      for (int c = b; c; c &= c - 1) {
        const int bit = c & -c;
        const double candidate = d[b ^ bit];
        if (candidate >= z) {
          z = candidate;
          a = bit;
        }
      }
      d[b] = z + w(k) * f[b];
      back[b] = __builtin_ctz((unsigned int)a);
    }
    for (int b = N - 1; b;) {
      const int k = size[b];
      o(i, k - 1) = back[b];
      path(i, k) = f[b];
      b ^= 1 << back[b];
    }
  }
  return py::make_tuple(orders, single, merit, maximum);
}

PYBIND11_MODULE(_package_path, m) { m.def("solve", &solve); }
