// Fine source intervals, equivalence by measurement, and a sparse dual solver.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace py = pybind11;
namespace {
using Run = std::pair<int, int>;
using Runs = std::vector<Run>;
using Ints = std::vector<int>;
using Vec = std::vector<double>;
using Signature = std::array<uint64_t, 6>;
template <class T>
using Input = py::array_t<T, py::array::c_style | py::array::forcecast>;

void need(bool x) {
  if (!x)
    throw std::invalid_argument("Invalid interval observation");
}
struct Item {
  int a, b, id;
  std::array<double, 4> mass;
  bool operator<(const Item &o) const {
    return std::tie(a, b, id) < std::tie(o.a, o.b, o.id);
  }
};
struct Hash {
  size_t operator()(const Signature &key) const {
    size_t h = 0;
    for (auto q : key)
      h ^= q + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};
void set(Signature &s, int j) { s[j / 64] |= uint64_t(1) << (j % 64); }
bool inside(const Runs &a, const Runs &b) {
  // a contains every component of b.
  size_t j = 0;
  for (auto [lo, hi] : b) {
    while (j < a.size() && a[j].second <= lo)
      ++j;
    if (j == a.size() || a[j].first > lo || a[j].second < hi)
      return false;
  }
  return true;
}

py::tuple make(const Runs &crops, const std::vector<Runs> &units,
               const std::vector<Ints> &lists, const Input<int> &ids,
               const Input<int> &ptr, const Input<int> &sizes,
               const Input<double> &logits, const Input<double> &intensity) {
  int nc = crops.size(), nu = units.size(), nr = nc + 2 * nu;
  need(nc <= 32 && nr <= 384 && nc == (int)lists.size());
  auto word = ids.unchecked<1>();
  auto p = ptr.unchecked<1>();
  auto len = sizes.unchecked<1>();
  auto val = logits.unchecked<2>();
  auto weight = intensity.unchecked<1>();
  need(len.shape(0) == val.shape(0) && val.shape(1) == 2 &&
       weight.shape(0) == nc);
  need(p.shape(0) == nc + 1 && p(0) == 0 && p(nc) == len.shape(0));
  int n = word.shape(0);
  for (auto &u : units) {
    int prev = 0;
    need(!u.empty() && u.size() <= 6);
    for (auto [a, b] : u) {
      need(prev <= a && a < b && b <= n);
      prev = b;
    }
  }
  std::vector<Item> items;
  items.reserve(len.shape(0) * 14);
  for (int j = 0; j < nc; ++j) {
    auto [a, b] = crops[j];
    need(0 <= a && a <= b && b <= n && p(j + 1) - p(j) == b - a);
    need(std::isfinite(weight(j)) && weight(j) > 0);
    int base = p(j) - a;
    int start = items.size();
    double best = -std::numeric_limits<double>::infinity();
    for (int left = a; left < b; ++left) {
      int l = base + left;
      need(len(l) >= 0 && len(l) < 100000);
      if (!len(l) || (left && word(left - 1) == word(left)))
        continue;
      int pieces = 0;
      for (int r = left; r < b; ++r) {
        int k = base + r;
        need(len(k) >= 0 && len(k) < 100000);
        pieces += len(k);
        if (pieces > 30)
          break;
        if (!len(k) || (r + 1 < n && word(r) == word(r + 1)))
          continue;
        double raw = val(l, 0) + val(k, 1);
        need(std::isfinite(raw));
        items.push_back({left, r + 1, -1, {raw, 0., 0., 0.}});
        best = std::max(best, raw);
      }
    }
    int stop = items.size();
    int many = 0;
    for (int k : lists[j]) {
      need(0 <= k && k < nu && a <= units[k].front().first &&
           units[k].back().second <= b);
      many += units[k].size() > 1;
    }
    need(stop > start || !many);
    double z[2] = {}, beta[2] = {1., .5};
    for (int k = start; k < stop; ++k) {
      auto &t = items[k].mass;
      double loss = t[0] - best;
      for (int h = 0; h < 2; ++h) {
        t[h] = std::exp(std::max(-50., beta[h] * loss));
        z[h] += t[h];
      }
    }
    for (int k = start; k < stop; ++k) {
      auto &t = items[k].mass;
      for (int h = 0; h < 2; ++h) {
        t[h] *= (many ? .98 : 1.) / z[h];
        t[h + 2] = t[h] * weight(j);
      }
    }
    for (int k : lists[j])
      if (units[k].size() > 1) {
        double u = .02 / many;
        items.push_back({units[k].front().first,
                         units[k].back().second,
                         k,
                         {u, u, u * weight(j), u * weight(j)}});
      }
  }
  std::stable_sort(items.begin(), items.end());
  int m = 0;
  for (int k = 0; k < (int)items.size(); ++k)
    if (!k || items[k - 1] < items[k])
      ++m;
  py::array_t<int> where({m, 4});
  py::array_t<double> prior({m, 4});
  auto ix = where.mutable_unchecked<2>();
  auto w = prior.mutable_unchecked<2>();
  std::unordered_map<Signature, int, Hash> groups;
  std::vector<Signature> rows;
  Ints addresses(nu, -1);
  int dest = 0;
  for (int k = 0; k < (int)items.size();) {
    auto &t = items[k];
    int h = k + 1;
    while (h < (int)items.size() && !(t < items[h])) {
      for (int i = 0; i < 4; ++i)
        t.mass[i] += items[h].mass[i];
      ++h;
    }
    Signature mask{};
    for (int j = 0; j < nc; ++j)
      if (crops[j].first <= t.a && t.b <= crops[j].second)
        set(mask, j);
    for (int j = 0; j < nu; ++j) {
      auto &u = units[j];
      if (u.front().first > t.a || u.back().second < t.b)
        continue;
      bool exact = t.id == j || (t.id < 0 && u.size() == 1);
      if (exact && t.id < 0)
        exact = (u.front().first == t.a && u.front().second == t.b);
      if (exact) {
        set(mask, nc + j);
        need(addresses[j] < 0);
        addresses[j] = dest;
      }
      bool ok = exact;
      if (!ok && t.id >= 0)
        ok = inside(u, units[t.id]);
      else if (!ok)
        for (auto [l, r] : u)
          if (l <= t.a && t.b <= r) {
            ok = true;
            break;
          }
      if (ok)
        set(mask, nc + nu + j);
    }
    auto [it, added] = groups.emplace(mask, (int)rows.size());
    if (added)
      rows.push_back(mask);
    ix(dest, 0) = t.a;
    ix(dest, 1) = t.b;
    ix(dest, 2) = it->second;
    ix(dest, 3) = h - k;
    for (int i = 0; i < 4; ++i)
      w(dest, i) = t.mass[i] / (h - k);
    ++dest;
    k = h;
  }
  need(dest == m);
  for (int id : addresses)
    need(id >= 0);
  py::array_t<uint8_t> A({nr, (int)rows.size()});
  auto M = A.mutable_unchecked<2>();
  for (int j = 0; j < nr; ++j)
    for (int k = 0; k < (int)rows.size(); ++k)
      M(j, k) = (rows[k][j / 64] >> (j % 64)) & 1;
  return py::make_tuple(where, prior, A, addresses);
}

// D(real || reference) evaluated without subtracting nearly equal first order
// terms.
double divg(double a, double b) {
  need(a > 0. && b > 0. && std::isfinite(a) && std::isfinite(b));
  double r = (a - b) / b;
  return std::abs(r) < 1.e-5 ? b * r * r * (.5 + r * (-1. / 6. + r / 12.))
                             : std::max(0., a * std::log(a / b) - a + b);
}

py::tuple solve(const Input<uint8_t> &matrix, const Vec &prior, const Vec &obs,
                const Vec &wt, double tol, int limit) {
  auto A = matrix.unchecked<2>();
  int m = A.shape(0), n = A.shape(1);
  need(m == (int)obs.size() && m == (int)wt.size() && n == (int)prior.size() &&
       limit >= 1 && limit < 100000);
  need(tol > 0. && std::isfinite(tol));
  std::vector<Ints> links(m);
  double unavoidable = 0.;
  for (int i = 0; i < m; ++i) {
    need(obs[i] > 0. && wt[i] > 0. && std::isfinite(obs[i]) &&
         std::isfinite(wt[i]));
    for (int j = 0; j < n; ++j)
      if (A(i, j))
        links[i].push_back(j);
    if (links[i].empty())
      unavoidable += wt[i] * obs[i];
  }
  for (double a : prior)
    need(a > 0. && std::isfinite(a));
  Vec nu = prior, y = obs, r(m), initial;
  int used = 0;
  double gap = 0., residual = 0., defect = 0.;
  while (used < limit) {
    ++used;
    for (int i = 0; i < m; ++i) {
      if (links[i].empty())
        continue;
      double mass = 0.;
      for (int j : links[i])
        mass += nu[j];
      double change = wt[i] / (1. + wt[i]) * std::log(mass / y[i]);
      double factor = std::exp(-change);
      r[i] += change;
      y[i] = obs[i] * std::exp(r[i] / wt[i]);
      for (int j : links[i])
        nu[j] *= factor;
    }
    if (used == 1)
      initial = nu;
    gap = residual = 0.;
    for (int i = 0; i < m; ++i) {
      if (links[i].empty())
        continue;
      double mass = 0.;
      for (int j : links[i])
        mass += nu[j];
      gap += wt[i] * divg(mass, y[i]);
      residual = std::max(residual, std::abs(std::log(mass / y[i])));
    }
    if (residual <= tol)
      break;
  }
  // Reconstruct from the dual for an independent gap check.
  Vec exponent(n, 0.);
  for (int i = 0; i < m; ++i)
    for (int j : links[i])
      exponent[j] -= r[i];
  for (int j = 0; j < n; ++j) {
    auto value = prior[j] * std::exp(exponent[j]);
    defect = std::max(defect, std::abs(std::log(value / nu[j])));
    nu[j] = value;
  }
  gap = residual = 0.;
  for (int i = 0; i < m; ++i)
    if (!links[i].empty()) {
      double mass = 0.;
      for (int j : links[i])
        mass += nu[j];
      gap += wt[i] * divg(mass, y[i]);
      residual = std::max(residual, std::abs(std::log(mass / y[i])));
    }
  return py::make_tuple(nu, r, initial, used, gap, residual, defect,
                        unavoidable);
}
} // namespace
PYBIND11_MODULE(_tarragon, m) {
  m.def("make", &make);
  m.def("solve", &solve);
}
