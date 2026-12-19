// Nonnegative coefficients of a polynomial in four square-zero commuting
// variables. Each request contributes either no mark or one term in exactly one
// category.
#include <algorithm>
#include <array>
#include <cmath>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Vec = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Mark = std::array<double, 16>;
using Gates = std::array<std::array<double, 5>, 2>;

static Mark include(const Mark &a, const double *u, double o) {
  Mark b = a;
  for (int h = 0; h < 4; ++h) {
    double d = o * u[h];
    int bit = 1 << h;
    for (int s = 0; s < 16; ++s)
      if (!(s & bit))
        b[s | bit] += d * a[s];
  }
  return b;
}

static Mark product(const Mark &a, const Mark &b) {
  Mark c{};
  for (int s = 0; s < 16; ++s) {
    for (int t = s; t; t = (t - 1) & s)
      c[s] += a[t] * b[s ^ t];
    c[s] += a[0] * b[s];
  }
  return c;
}

static Gates gates(const Mark &a, const double *count) {
  Gates g{};
  for (int s = 0; s < 16; ++s) {
    int k = __builtin_popcount(static_cast<unsigned>(s));
    g[0][k] += a[s];
    double v = 0;
    for (int h = 0; h < 4; ++h)
      if (!(s & (1 << h)))
        v += count[h];
    g[1][k] += a[s] * v;
  }
  return g;
}

static double posterior(double p, double up, double down) {
  return p * up / ((1. - p) * down + p * up);
}

static double eval(const Gates &g, double alpha, double p) {
  const auto &a = g[0];
  const auto &b = g[1];
  double down = a[0] + a[1] + alpha * (a[2] + alpha * (a[3] + alpha * a[4]));
  double up = b[0] + alpha * (b[1] + alpha * (b[2] + alpha * b[3]));
  return posterior(p, up, down);
}

static Vec infer(Vec mass, Vec freq, Vec powers, bool batch) {
  if (mass.ndim() != 2 || mass.shape(0) < 1 || mass.shape(0) > 10000 ||
      mass.shape(1) < 1 || freq.ndim() != 2 || freq.shape(0) != mass.shape(0) ||
      freq.shape(1) != 4 || powers.ndim() != 1 || powers.size() < 1 ||
      powers.size() > 12 || mass.size() * powers.size() > 40000000)
    throw std::invalid_argument("Check record shapes");
  int n = mass.shape(0), m = mass.shape(1), r = powers.size();
  for (int i = 0; i < r; ++i)
    if (!(powers.data()[i] >= 1. && powers.data()[i] <= 32.))
      throw std::invalid_argument("Bad attraction");
  for (int i = 0; i < n; ++i) {
    const double *t = freq.data() + 4 * i;
    double v = 0;
    for (int k = 0; k < 4; ++k) {
      if (!(t[k] >= 0. && t[k] <= 1. + 1.e-11))
        throw std::invalid_argument("Bad class probability");
      v += t[k];
    }
    if (std::abs(v - 1.) > 1.e-11)
      throw std::invalid_argument("Count probabilities must sum to one");
  }
  Vec out({2, r, n, m});
  auto q = out.mutable_unchecked<4>();
  auto p = mass.unchecked<2>();
  // The online computation needs neither a prefix table nor any reverse
  // traversal.
  std::vector<Mark> before(batch ? n : 0);
  using Free = std::array<double, 12>;
  std::vector<Free> unused(batch ? n : 0);
  for (int j = 0; j < m; ++j) {
    Mark state{1.};
    Free blank{};
    blank.fill(1.);
    auto add = [&](double t) {
      for (int k = 0; k < r; ++k)
        blank[k] *= (1. - t) / (1. + (powers.data()[k] - 1.) * t);
    };
    auto write = [&](int i, const Mark &other, const Free &empty) {
      Gates g = gates(other, freq.data() + 4 * i);
      double t = p(i, j);
      for (int k = 0; k < r; ++k) {
        double a = powers.data()[k];
        q(0, k, i, j) = eval(g, a, t);
        // Probability that no other entry is marked under independently tilted
        // odds.
        q(1, k, i, j) = posterior(t, a, 1. + (a - 1.) * empty[k]);
      }
    };
    for (int i = 0; i < n; ++i) {
      double t = p(i, j);
      if (!(t > 1.e-9 && t < 1. - 1.e-9))
        throw std::invalid_argument("Need interior mark probabilities");
      if (batch) {
        before[i] = state;
        unused[i] = blank;
      } else {
        write(i, state, blank);
      }
      state = include(state, freq.data() + 4 * i, t / (1. - t));
      add(t);
    }
    if (batch) {
      state = Mark{1.};
      blank.fill(1.);
      for (int i = n - 1; i >= 0; --i) {
        auto combined = unused[i];
        for (int k = 0; k < r; ++k)
          combined[k] *= blank[k];
        write(i, product(before[i], state), combined);
        double t = p(i, j);
        state = include(state, freq.data() + 4 * i, t / (1. - t));
        add(t);
      }
    }
  }
  return out;
}

PYBIND11_MODULE(_flock, m) { m.def("infer", &infer); }
