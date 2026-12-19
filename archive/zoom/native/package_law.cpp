// Compute the first-order and pairwise masses without creating a
// query-by-hypothesis array.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Vec = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Item = std::array<int, 4>;

static py::tuple posterior(const Vec &unary, const Vec &pair, const Vec &prior,
                           double alpha, double temp, bool second) {
  auto s = unary.unchecked<2>();
  auto e = pair.unchecked<3>();
  auto r = prior.unchecked<2>();
  const auto q = s.shape(0);
  const auto n = s.shape(1);
  const auto m = r.shape(1);
  if (!(temp > 0) || !std::isfinite(temp + alpha) || n > 32 || n < 1 ||
      e.shape(0) != q || e.shape(1) != n || e.shape(2) != n ||
      r.shape(0) != q || m < 1 || m > 4 || m > n)
    throw std::invalid_argument("Check inputs to package distribution");
  py::array_t<double> info({q, py::ssize_t(3), n});
  py::array_t<double> joint({q, py::ssize_t(second ? 4 : 0), n, n});
  py::array_t<double> norm({q, m});
  std::fill_n(info.mutable_data(), info.size(), 0.);
  if (second)
    std::fill_n(joint.mutable_data(), joint.size(), 0.);
  auto a = info.mutable_unchecked<3>();
  auto b = joint.mutable_unchecked<4>();
  auto z = norm.mutable_unchecked<2>();
  std::array<std::vector<Item>, 4> ids;
  for (int i = 0; i < n; ++i) {
    ids[0].push_back({i, 0, 0, 0});
    if (m < 2)
      continue;
    for (int j = i + 1; j < n; ++j) {
      ids[1].push_back({i, j, 0, 0});
      if (m < 3)
        continue;
      for (int k = j + 1; k < n; ++k) {
        ids[2].push_back({i, j, k, 0});
        if (m == 4)
          for (int l = k + 1; l < n; ++l)
            ids[3].push_back({i, j, k, l});
      }
    }
  }
  std::vector<double> vals;
  for (py::ssize_t v = 0; v < q; ++v) {
    double sum = 0.;
    for (int h = 1; h <= m; ++h) {
      const auto &active = ids[h - 1];
      vals.resize(active.size());
      double maximum = -std::numeric_limits<double>::infinity();
      const double amount = r(v, h - 1);
      if (!std::isfinite(amount) || amount < 0.)
        throw std::invalid_argument("Invalid probability");
      sum += amount;
      if (amount == 0.) {
        z(v, h - 1) = std::numeric_limits<double>::infinity();
        continue;
      }
      for (size_t t = 0; t < active.size(); ++t) {
        const auto &cols = active[t];
        double main = 0., link = 0.;
        for (int p = 0; p < h; ++p) {
          main += s(v, cols[p]);
          for (int u = p + 1; u < h; ++u)
            link += e(v, cols[p], cols[u]);
        }
        const double score =
            (h == 1 ? main : (1. - alpha) * main + alpha / (h - 1) * link) /
            temp;
        if (!std::isfinite(score))
          throw std::invalid_argument("Nonfinite package score");
        maximum = std::max(maximum, score);
        vals[t] = score;
      }
      double mass = 0.;
      for (auto &value : vals) {
        value = std::exp(value - maximum);
        mass += value;
      }
      z(v, h - 1) = maximum + std::log(mass) - std::log(amount);
      const double scale = amount / mass;
      for (size_t t = 0; t < active.size(); ++t) {
        const auto &cols = active[t];
        const double w = vals[t] * scale;
        if (h == 1)
          a(v, 2, cols[0]) = w;
        for (int p = 0; p < h; ++p) {
          int i = cols[p];
          a(v, 0, i) += w;
          a(v, 1, i) += w / h;
          if (second && h >= 2) {
            double nominal = w / (h - 1);
            double split = nominal / h;
            for (int u = p + 1; u < h; ++u) {
              int j = cols[u];
              b(v, 0, i, j) += nominal;
              b(v, 1, i, j) += split;
              if (h <= 3) {
                b(v, 2, i, j) += nominal;
                b(v, 3, i, j) += split;
              }
            }
          }
        }
      }
    }
    if (std::abs(sum - 1.) > 1.e-10)
      throw std::invalid_argument("Expected normalized size probabilities");
    if (second)
      for (int t = 0; t < 4; ++t)
        for (int i = 0; i < n; ++i)
          for (int j = i + 1; j < n; ++j)
            b(v, t, j, i) = b(v, t, i, j);
  }
  return py::make_tuple(info, joint, norm);
}
PYBIND11_MODULE(_package_law, m) { m.def("posterior", &posterior); }
