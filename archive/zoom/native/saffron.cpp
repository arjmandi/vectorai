// Sweep the beginning of each excerpt right to left. At position a the tree
// contains all source states starting at or after a, indexed by exclusive end.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace py = pybind11;
namespace {
template <class T>
using Input = py::array_t<T, py::array::c_style | py::array::forcecast>;
void need(bool x) {
  if (!x)
    throw std::invalid_argument("Check admissible path or source geometry");
}
using Runs = std::array<std::pair<int, int>, 3>;
using Menu = std::vector<Runs>;
Menu geometry(const Input<int> &z) {
  need(z.ndim() == 3 && z.shape(1) == 3 && z.shape(2) == 2);
  auto a = z.unchecked<3>();
  Menu v(z.shape(0));
  for (size_t j = 0; j < v.size(); ++j) {
    int b = -1;
    for (int k = 0; k < 3; ++k) {
      auto [left, right] = std::make_pair(a(j, k, 0), a(j, k, 1));
      if (left == -1) {
        need(right == -1);
        b = std::numeric_limits<int>::max();
      } else {
        need(left > b && right > left);
        b = right;
      }
      v[j][k] = {left, right};
    }
  }
  return v;
}

py::array_t<double> covered(Input<int> views, Input<int> events,
                            Input<double> weights) {
  Menu v = geometry(views);
  need(events.ndim() == 2 && events.shape(1) >= 2 && weights.ndim() == 2 &&
       events.shape(0) == weights.shape(0));
  int n = events.shape(0), d = weights.shape(1);
  need(d > 0);
  auto pair = events.unchecked<2>();
  auto w = weights.unchecked<2>();
  for (int j = 0; j < n; ++j) {
    need(pair(j, 0) >= 0 && pair(j, 0) < pair(j, 1) &&
         (!j || pair(j, 0) >= pair(j - 1, 0)));
    for (int k = 0; k < d; ++k)
      need(w(j, k) >= 0 && std::isfinite(w(j, k)));
  }
  std::vector<std::tuple<int, int, int>> goal;
  std::vector<int> ends;
  for (size_t j = 0; j < v.size(); ++j)
    for (auto [a, b] : v[j])
      if (a >= 0) {
        goal.emplace_back(a, b, j);
        ends.push_back(b);
      }
  std::sort(goal.rbegin(), goal.rend());
  std::sort(ends.begin(), ends.end());
  ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
  int span = ends.size();
  std::vector<double> bit((span + 1) * d, 0.);
  py::array_t<double> result({int(v.size()), d});
  std::fill(result.mutable_data(), result.mutable_data() + result.size(), 0.);
  auto out = result.mutable_unchecked<2>();
  int j = n;
  auto index = [&](int pos) {
    return int(std::lower_bound(ends.begin(), ends.end(), pos) - ends.begin()) +
           1;
  };
  for (auto [a, b, i] : goal) {
    while (j > 0 && pair(j - 1, 0) >= a) {
      --j;
      for (int y = index(pair(j, 1)); y <= span; y += y & -y)
        for (int k = 0; k < d; ++k)
          bit[y * d + k] += w(j, k);
    }
    for (int y = index(b); y; y -= y & -y)
      for (int k = 0; k < d; ++k)
        out(i, k) += bit[y * d + k];
  }
  return result;
}

bool inside(const Runs &small, const Runs &large) {
  int j = 0;
  for (auto [a, b] : small) {
    if (a < 0)
      return true;
    while (j < 3 && large[j].second < a)
      ++j;
    if (j == 3 || large[j].first > a || large[j].second < b)
      return false;
  }
  return true;
}

py::array_t<int> solve(Input<int> views, Input<int> breaks,
                       Input<double> scores, Input<bool> valid) {
  Menu v = geometry(views);
  int n = v.size();
  need(breaks.ndim() == 1 && breaks.size() == 4 && scores.ndim() == 2 &&
       scores.shape(0) == n && valid.ndim() == 2 && valid.shape(0) == n &&
       valid.shape(1) == scores.shape(1));
  auto p = breaks.unchecked<1>();
  need(p(0) == 0 && p(3) == n && p(0) < p(1) && p(1) < p(2) && p(2) < n);
  auto s = scores.unchecked<2>();
  auto ok = valid.unchecked<2>();
  int d = scores.shape(1);
  need(d > 0 && d <= 4096);
  constexpr double missing = -std::numeric_limits<double>::infinity();
  std::vector<double> best(n * d, missing);
  std::vector<int> from(n * d, -1);
  for (int j = 0; j < n; ++j)
    for (int k = 0; k < d; ++k) {
      need(std::isfinite(s(j, k)));
      if (j < p(1) && ok(j, k))
        best[j * d + k] = s(j, k);
    }
  for (int level = 1; level < 3; ++level) {
    for (int j = p(level); j < p(level + 1); ++j) {
      for (int i = p(level - 1); i < p(level); ++i)
        if (inside(v[i], v[j])) {
          for (int k = 0; k < d; ++k)
            if (best[i * d + k] > best[j * d + k]) {
              best[j * d + k] = best[i * d + k];
              from[j * d + k] = i;
            }
        }
      for (int k = 0; k < d; ++k)
        best[j * d + k] = ok(j, k) ? best[j * d + k] + s(j, k) : missing;
    }
  }
  py::array_t<int> result({d, 3});
  auto out = result.mutable_unchecked<2>();
  for (int k = 0; k < d; ++k) {
    int ix = -1;
    double m = missing;
    for (int j = p(2); j < n; ++j)
      if (best[j * d + k] > m) {
        m = best[j * d + k];
        ix = j;
      }
    for (int level = 2; level >= 0; --level) {
      need(ix >= p(level) && ix < p(level + 1) && ok(ix, k));
      out(k, level) = ix;
      ix = from[ix * d + k];
    }
  }
  return result;
}
} // namespace

PYBIND11_MODULE(_saffron, m) {
  m.def("covered", &covered);
  m.def("solve", &solve);
}
