// Forward and backward sums over all strictly increasing equal-token matchings.
// A path is a set of paired positions. Gaps do not generate additional paths.
#include <algorithm>
#include <cmath>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace py = pybind11;
using Vec = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Index = py::array_t<int, py::array::c_style | py::array::forcecast>;
static constexpr double NONE = -std::numeric_limits<double>::infinity();

static double add(double x, double y) {
  if (x == NONE)
    return y;
  if (y == NONE)
    return x;
  return std::max(x, y) + std::log1p(std::exp(-std::abs(x - y)));
}

struct Tree {
  std::vector<double> sums;
  explicit Tree(int m) : sums(m + 1, NONE) {}
  void insert(int j, double v) {
    for (int p = j + 1; p < static_cast<int>(sums.size()); p += p & -p)
      sums[p] = add(sums[p], v);
  }
  // Returns log(1 + sum(exp(value)) over columns strictly before j).
  double prior(int j) const {
    double v = 0.;
    for (int p = j; p > 0; p -= p & -p)
      v = add(v, sums[p]);
    return v;
  }
};

struct Match {
  int j;
  double forward = NONE, backward = NONE;
  double initial = NONE; // first pairing belonging to this source word
  int prev = -1;         // equal-token match at i-1, j-1 if it exists
};

static py::tuple marginals(const Index &source, const Index &target,
                           const Index &groups, const Vec &raw,
                           const Vec &join) {
  auto x = source.unchecked<1>();
  auto y = target.unchecked<1>();
  auto g = groups.unchecked<1>();
  auto z = raw.unchecked<1>();
  auto b = join.unchecked<1>();
  if (x.shape(0) > 100000000 || y.shape(0) > 100000000 ||
      x.shape(0) != g.shape(0) || x.shape(0) != z.shape(0) ||
      std::max<py::ssize_t>(0, x.shape(0) - 1) != b.shape(0))
    throw std::invalid_argument("Check token and weight sizes");
  const int n = x.shape(0), m = y.shape(0);
  std::vector<double> gain(n, NONE);
  for (int i = 0; i < n; ++i) {
    if (g(i) < 0 || (i > 0 && g(i) < g(i - 1)) || !std::isfinite(z(i)))
      throw std::invalid_argument("Invalid owner or match score");
    if (i > 0) {
      double v = b(i - 1);
      if (!std::isfinite(v) || v < 0)
        throw std::invalid_argument(
            "Run log bonus must be finite and nonnegative");
      if (v > 0)
        gain[i - 1] = v + std::log(-std::expm1(-v));
    }
  }
  std::unordered_map<int, std::vector<int>> where;
  for (int j = 0; j < m; ++j)
    where[y(j)].push_back(j);
  std::vector<Match> a;
  std::vector<int> ptr(n + 1, 0);
  for (int i = 0; i < n; ++i) {
    const auto it = where.find(x(i));
    if (it != where.end()) {
      if (a.size() + it->second.size() > std::numeric_limits<int>::max())
        throw std::length_error("Too many coincidences for int indexing");
      for (int j : it->second)
        a.push_back({j});
    }
    ptr[i + 1] = static_cast<int>(a.size());
  }
  // Prefix and suffix scans. Defer inserts until the whole current row
  // has been read so a token cannot be paired twice in a single path.
  double total = 0.;
  for (int reverse = 0; reverse < 2; ++reverse) {
    Tree sums(m), older(reverse ? 0 : m);
    int prior = 0;
    std::vector<int> last(m, -1);
    for (int step = 0; step < n; ++step) {
      int i = reverse ? n - 1 - step : step;
      if (!reverse && i && g(i) != g(i - 1)) {
        while (prior < ptr[i]) {
          older.insert(a[prior].j, a[prior].forward);
          ++prior;
        }
      }
      for (int k = ptr[i]; k < ptr[i + 1]; ++k) {
        Match &h = a[k];
        int j = reverse ? m - 1 - h.j : h.j;
        int other = reverse ? i + 1 : i - 1;
        int prev = j > 0 ? last[j - 1] : -1;
        if (!step || prev < ptr[other] || prev >= ptr[other + 1])
          prev = -1;
        double bonus = NONE;
        if (prev >= 0)
          bonus = gain[std::min(i, other)] +
                  (reverse ? a[prev].backward : a[prev].forward);
        double value = z(i) + add(sums.prior(j), bonus);
        if (reverse)
          h.backward = value;
        else {
          h.forward = value;
          h.prev = prev;
          double extra = (i > 0 && g(i) != g(i - 1)) ? bonus : NONE;
          h.initial = z(i) + add(older.prior(j), extra);
        }
      }
      for (int k = ptr[i]; k < ptr[i + 1]; ++k) {
        int j = reverse ? m - 1 - a[k].j : a[k].j;
        sums.insert(j, reverse ? a[k].backward : a[k].forward);
        last[j] = k;
      }
    }
    if (!reverse)
      total = sums.prior(m);
    else if (!std::isfinite(total) || !std::isfinite(sums.prior(m)) ||
             std::abs(total - sums.prior(m)) > 1.e-9 * (1. + std::abs(total)))
      throw std::runtime_error("Mismatched forward and backward sums");
  }

  py::array_t<double> info({n, 3});
  std::fill_n(info.mutable_data(), info.size(), 0.);
  auto q = info.mutable_unchecked<2>();
  for (int i = 0; i < n; ++i) {
    for (int k = ptr[i]; k < ptr[i + 1]; ++k) {
      const auto &h = a[k];
      const double suffix = h.backward - z(i) - total;
      q(i, 0) += std::exp(h.forward + suffix);
      q(i, 1) += std::exp(h.initial + suffix);
      if (h.prev >= 0)
        q(i - 1, 2) +=
            std::exp(a[h.prev].forward + b(i - 1) + h.backward - total);
    }
  }
  return py::make_tuple(total, info, a.size());
}

PYBIND11_MODULE(_draft, m) { m.def("marginals", &marginals); }
