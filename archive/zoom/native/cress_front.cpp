// Cost and quality references for many paired book draws. Each record is one
// policy over the entire resampled set. No best-method-per-question selection.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>
namespace py = pybind11;
namespace {
template <class T>
using View = py::array_t<T, py::array::c_style | py::array::forcecast>;
using Cost = std::int64_t;
constexpr int D = 8;
enum Kind { FIXED, MIXTURE, CAPPED, PAID, NESTED, EIGHT, DIRECT, ALL, COUNT };
constexpr int N = 3;
constexpr int Floors = N + 1;
constexpr int Markets = 3;
constexpr double epsilon = 1.e-8;
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

struct Best {
  std::array<double, D> value;
  std::array<int, D> id;
  Best() {
    value.fill(-std::numeric_limits<double>::infinity());
    id.fill(-1);
  }
  inline void update(const double *x, int j) {
    for (int h = 0; h < D; ++h) {
      if (x[h] > value[h]) {
        value[h] = x[h];
        id[h] = j;
      }
    }
  }
};
struct Point {
  Cost cost;
  double v;
  int j;
};

void require(bool ok) {
  if (!ok)
    throw std::invalid_argument("Invalid CRESS frontier arguments");
}

void add(std::vector<Point> &upper, Point next) {
  if (!upper.empty() && next.v <= upper.back().v)
    return;
  while (upper.size() >= 2) {
    Point a = upper[upper.size() - 2], b = upper.back();
    if ((b.v - a.v) * (next.cost - b.cost) > (next.v - b.v) * (b.cost - a.cost))
      break;
    upper.pop_back();
  }
  upper.push_back(next);
}

py::tuple frontier(const View<double> &x, const View<Cost> &cost,
                   const View<int> &flags, const View<int> &anchors,
                   const View<Cost> &eight) {
  require(x.ndim() == 3 && cost.ndim() == 2 && flags.ndim() == 2 &&
          anchors.ndim() == 1 && eight.ndim() == 1);
  require(x.shape(0) > 0 && x.shape(0) < 100000 && x.shape(1) > 0 &&
          x.shape(1) < 1000000 && x.shape(2) == D);
  int B = x.shape(0), M = x.shape(1);
  require(cost.shape(0) == B && cost.shape(1) == M && flags.shape(0) == M &&
          flags.shape(1) == 5);
  require(anchors.shape(0) == Floors && eight.shape(0) == B);
  auto a = anchors.data();
  for (int k = 0; k < Floors; ++k)
    require(a[k] >= 0 && a[k] < M);
  py::array_t<double> result({B, N, int(COUNT), D});
  py::array_t<int> left({B, N, int(COUNT), D}), right({B, N, D}),
      best({B, Floors, 2, Markets});
  py::array_t<double> fraction({B, N, D});
  auto ans = result.mutable_unchecked<4>();
  auto who = left.mutable_unchecked<4>();
  auto alt = right.mutable_unchecked<3>();
  auto part = fraction.mutable_unchecked<3>();
  auto lowest = best.mutable_unchecked<4>();
  auto typ = flags.unchecked<2>();
  for (int r = 0; r < B; ++r) {
    Best policies[N][COUNT];
    std::map<Cost, Best> same;
    auto y = x.data(r, 0, 0);
    auto p = cost.data(r, 0);
    for (int k = 0; k < Floors; ++k)
      for (int t = 0; t <= 1; ++t)
        for (int g = 0; g < Markets; ++g)
          lowest(r, k, t, g) = -1;
    for (int j = 0; j < M; ++j) {
      const auto v = y + j * D;
      for (int h = 0; h < D; ++h)
        require(std::isfinite(v[h]));
      require(p[j] >= 0);
      bool fixed = typ(j, 0), cap = typ(j, 1), direct = typ(j, 2),
           nested = typ(j, 3), real = typ(j, 4);
      if (!real)
        continue;
      if (fixed)
        same[p[j]].update(v, j);
      policies[0][ALL].update(v, j);
      if (direct) {
        policies[0][DIRECT].update(v, j);
        if (p[j] <= eight.data()[r])
          policies[0][EIGHT].update(v, j);
      }
      for (int k = 0; k < N; ++k) {
        if (p[j] > p[a[k]])
          continue;
        if (direct) {
          policies[k][PAID].update(v, j);
          if (nested)
            policies[k][NESTED].update(v, j);
        }
        if (cap || fixed)
          policies[k][CAPPED].update(v, j);
        if (fixed)
          policies[k][FIXED].update(v, j);
      }
      if (!fixed && !direct)
        continue;
      for (int k = 0; k < Floors; ++k) {
        const auto ref = y + D * a[k];
        double deficit = 0.;
        for (int h = 0; h < 6; ++h)
          deficit = std::max(deficit, ref[h] - v[h]);
        for (int t = 0; t <= 1; ++t) {
          if (deficit > t + epsilon)
            continue;
          for (int g = 0; g < Markets; ++g) {
            if ((g == 0 && !fixed) || (g == 1 && !direct))
              continue;
            int &q = lowest(r, k, t, g);
            if (q < 0 || p[j] < p[q])
              q = j;
          }
        }
      }
    }
    for (int k = 0; k < N; ++k)
      for (int t = 0; t < COUNT; ++t) {
        const auto &c = policies[t >= EIGHT ? 0 : k][t];
        for (int h = 0; h < D; ++h) {
          ans(r, k, t, h) = c.id[h] < 0 ? nan : c.value[h];
          who(r, k, t, h) = c.id[h];
        }
      }
    std::vector<Point> upper;
    for (int h = 0; h < D; ++h) {
      upper.clear();
      for (auto &row : same)
        add(upper, Point{row.first, row.second.value[h], row.second.id[h]});
      for (int k = 0; k < N; ++k) {
        Cost budget = p[a[k]];
        part(r, k, h) = 0.;
        alt(r, k, h) = -1;
        if (upper.empty() || budget < upper[0].cost)
          continue;
        size_t i = 0;
        while (i + 1 < upper.size() && upper[i + 1].cost <= budget)
          ++i;
        auto l = upper[i], u = l;
        if (i + 1 < upper.size() && l.cost < budget)
          u = upper[i + 1];
        double w = (u.cost == l.cost)
                       ? 0.
                       : double(budget - l.cost) / double(u.cost - l.cost);
        who(r, k, MIXTURE, h) = l.j;
        alt(r, k, h) = u.j;
        part(r, k, h) = w;
        ans(r, k, MIXTURE, h) = l.v + w * (u.v - l.v);
      }
    }
  }
  return py::make_tuple(result, left, right, fraction, best);
}
} // namespace
PYBIND11_MODULE(_cress_front, m) { m.def("frontier", &frontier); }
