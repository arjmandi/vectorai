// Upper envelope of the legal three-level choices. Input only contains the
// current means and hypothetical Gaussian loadings, never hidden observations.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace py = pybind11;
template <class T>
using Matrix = py::array_t<T, py::array::c_style | py::array::forcecast>;

namespace {
using Path = std::array<int, 3>;
struct Row {
  int mid;
  std::vector<int> a, c;
};
struct Line {
  double u, b;
};

constexpr double neg = -std::numeric_limits<double>::infinity();

void require(bool ok) {
  if (!ok)
    throw std::invalid_argument("Invalid CRESS array or graph");
}

inline double excess(double x) {
  x = std::abs(x);
  if (x > 39.0)
    return 0.0;
  return std::max(0.0, 0.39894228040143267794 * std::exp(-0.5 * x * x) -
                           0.5 * x * std::erfc(0.70710678118654752440 * x));
}

class Graph {
  int n;
  std::vector<Row> rows;
  std::int64_t paths = 0;
  // Type = -1 or +1 for left and right infinity, 0 at a finite point.
  template <int Type>
  Line support(const double *u, const double *b, double *s,
               double x = 0.0) const {
    for (int i = 0; i < n; ++i) {
      if constexpr (Type == 0)
        s[i] = u[i] + b[i] * x;
      else
        s[i] = Type * b[i];
    }
    auto best = [s, u](const std::vector<int> &ids) {
      int j = ids[0];
      double hi = s[j];
      for (int k : ids) {
        if (s[k] > hi || (Type != 0 && s[k] == hi && u[k] > u[j])) {
          j = k;
          hi = s[k];
        }
      }
      return j;
    };
    double high = neg;
    Line line{neg, 0};
    for (const Row &z : rows) {
      int i = best(z.a), k = best(z.c), j = z.mid;
      double sum = (s[i] + s[j]) + s[k];
      if (sum < high)
        continue;
      double intercept = (u[i] + u[j]) + u[k];
      if (sum > high || (Type != 0 && intercept > line.u)) {
        high = sum;
        line = {intercept, (b[i] + b[j]) + b[k]};
      }
    }
    return line;
  }

public:
  Graph(const Matrix<bool> &left, const Matrix<bool> &right) {
    require(left.ndim() == 2 && right.ndim() == 2);
    require(left.shape(1) == right.shape(0));
    for (auto count : {left.shape(0), left.shape(1), right.shape(1)})
      require(count > 0 && count <= 512);
    auto a = left.unchecked<2>();
    auto b = right.unchecked<2>();
    int ni = left.shape(0), nj = left.shape(1), nk = right.shape(1);
    n = ni + nj + nk;
    for (int j = 0; j < nj; ++j) {
      Row z{ni + j, {}, {}};
      for (int i = 0; i < ni; ++i)
        if (a(i, j))
          z.a.push_back(i);
      for (int k = 0; k < nk; ++k)
        if (b(j, k))
          z.c.push_back(ni + nj + k);
      if (z.a.empty() || z.c.empty())
        continue;
      paths += z.a.size() * z.c.size();
      rows.push_back(std::move(z));
    }
    require(!rows.empty());
  }

  std::int64_t count() const { return paths; }

  // Max scores through each node. A score of -infinity forbids that node.
  py::tuple profile(const Matrix<double> &base) const {
    require(base.ndim() == 1 && base.shape(0) == n);
    const double *u = base.data();
    py::array_t<double> conditional(n);
    auto a = conditional.mutable_data();
    for (int i = 0; i < n; ++i) {
      require(u[i] == neg || (std::isfinite(u[i]) && std::abs(u[i]) < 1.0e8));
      a[i] = neg;
    }
    double v = neg;
    Path winner{-1, -1, -1};
    auto arg = [u](const std::vector<int> &ids) {
      int j = ids[0];
      for (int k : ids)
        if (u[k] > u[j])
          j = k;
      return j;
    };
    for (const Row &z : rows) {
      int i = arg(z.a), k = arg(z.c), j = z.mid;
      double sum = (u[i] + u[j]) + u[k];
      if (sum == neg)
        continue;
      a[j] = sum;
      if (sum > v || (sum == v && k < winner[2])) {
        // Rows and endpoint lists are sorted, so j then i ties keep the earlier
        // node.
        v = sum;
        winner = {i, j, k};
      }
      for (int p : z.a)
        a[p] = std::max(a[p], (u[p] + u[j]) + u[k]);
      for (int p : z.c)
        a[p] = std::max(a[p], (u[i] + u[j]) + u[p]);
    }
    return py::make_tuple(winner, v, conditional);
  }

  py::tuple gains(const Matrix<double> &base,
                  const Matrix<double> &slopes) const {
    require(base.ndim() == 1 && base.shape(0) == n && slopes.ndim() == 2 &&
            slopes.shape(1) == n);
    const double *u = base.data();
    for (int i = 0; i < n; ++i)
      require(std::isfinite(u[i]) && std::abs(u[i]) < 1.0e8);
    py::array_t<double> result(slopes.shape(0));
    py::array_t<int> probes(slopes.shape(0));
    std::vector<double> scratch(n);
    std::vector<std::pair<Line, Line>> stack;
    for (py::ssize_t t = 0; t < slopes.shape(0); ++t) {
      const double *b = slopes.data(t, 0);
      for (int i = 0; i < n; ++i)
        require(std::isfinite(b[i]) && std::abs(b[i]) < 1.0e8);
      auto lo = support<-1>(u, b, scratch.data());
      auto hi = support<1>(u, b, scratch.data());
      int count = 2;
      if (hi.b > lo.b)
        stack.emplace_back(lo, hi);
      double value = 0;
      while (!stack.empty()) {
        auto [l, r] = stack.back();
        stack.pop_back();
        double width = r.b - l.b;
        // Intersections beyond 39 still need an oracle query. A stronger
        // alternative can create an earlier corner inside the Gaussian mass.
        double x = (l.u - r.u) / width;
        if (!std::isfinite(x))
          x = std::copysign(1.0e200, x);
        x = std::clamp(x, -1.0e200, 1.0e200);
        Line m = support<0>(u, b, scratch.data(), x);
        if (++count > 2 * paths + 3)
          throw std::runtime_error("Too many CRESS support calls");
        // Even a collinear tie at a new slope is a valid subdivision.
        if (l.b < m.b && m.b < r.b) {
          stack.emplace_back(m, r);
          stack.emplace_back(l, m);
        } else
          value += width * excess(x);
      }
      result.mutable_at(t) = value;
      probes.mutable_at(t) = count;
    }
    return py::make_tuple(result, probes);
  }
};
} // namespace
PYBIND11_MODULE(_cress, m) {
  py::class_<Graph>(m, "Graph")
      .def(py::init<const Matrix<bool> &, const Matrix<bool> &>())
      .def("profile", &Graph::profile)
      .def("gains", &Graph::gains)
      .def_property_readonly("paths", &Graph::count);
}
