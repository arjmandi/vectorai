// Decide simultaneous normalized regret feasibility over a product of unequal
// intervals. A state budget yields an explicit unresolved status, never an
// approximate yes or no.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <unordered_set>
#include <vector>
namespace py = pybind11;
using Vec = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Ind = py::array_t<int, py::array::c_style | py::array::forcecast>;
using Mask = uint64_t;
constexpr int N = 63;
using Weights = std::array<double, N>;
using Indices = std::array<int, N>;
using Row = std::pair<double, int>;
static inline Mask bit(int i) { return Mask(1) << i; }

struct Gate {
  int n, kmax;
  Mask cuts = 0;
  Weights l, a, p;
  std::array<Mask, N> parent{};
  Indices hint{}, path{}, high{}, low{};
  struct Dual {
    double threshold, offset;
    Weights gain;
    Indices order;
  };
  std::vector<Dual> dual;
  std::unordered_set<Mask> failed;
  int visits = 0, pruned = 0, budget;
  double limit, guard;
  bool state_limit = false;

  bool cut(int k) const { return cuts & bit(k - 1); }

  // The competitor replaces the weakest selected masses by the strongest
  // outside. Stop as soon as the next replacement cannot help.
  bool prefix(Mask used, int k) const {
    int i = 0, j = 0;
    double sum = 0;
    for (int t = 0; t < std::min(k, n - k); ++t) {
      while (used & bit(high[i]))
        ++i;
      while (!(used & bit(low[j])))
        ++j;
      double delta = a[high[i++]] - l[low[j++]];
      if (delta <= 0)
        break;
      sum += delta;
      if (sum > limit)
        return false;
    }
    return true;
  }
  bool validate() const {
    Mask m = 0;
    for (int i = 0; i < kmax; ++i) {
      m |= bit(path[i]);
      if (cut(i + 1) && !prefix(m, i + 1))
        return false;
    }
    return true;
  }
  void init_dual() {
    std::vector<double> points;
    for (int i = 0; i < n; ++i) {
      points.push_back(a[i]);
      points.push_back(l[i]);
    }
    std::sort(points.begin(), points.end());
    points.erase(std::unique(points.begin(), points.end()), points.end());
    dual.reserve(points.size());
    for (double x : points) {
      Dual d{};
      d.threshold = x;
      d.offset = 0;
      for (int i = 0; i < n; ++i) {
        double dif = std::max(0., a[i] - x);
        d.offset += dif;
        d.gain[i] = std::min(l[i], x) + dif;
        d.order[i] = i;
      }
      std::sort(d.order.begin(), d.order.begin() + n,
                [&](int i, int j) { return d.gain[i] > d.gain[j]; });
      dual.push_back(d);
    }
  }

  // With the current prefix forced in, relax all other constraints except cut
  // k. Minimize the top-sum dual over its breakpoints and fill the remaining
  // slots by gain.
  bool can_extend(Mask used, int depth, int k) const {
    for (const Dual &d : dual) {
      double gap = k * d.threshold + d.offset - limit;
      int slots = k - depth;
      Mask idxs = used;
      while (idxs) {
        int i = __builtin_ctzll(idxs);
        idxs &= idxs - 1;
        gap -= d.gain[i];
      }
      for (int j = 0; slots > 0; ++j) {
        int i = d.order[j];
        if (!(used & bit(i))) {
          gap -= d.gain[i];
          --slots;
        }
      }
      if (gap <= guard)
        return true;
    }
    return false;
  }
  bool visit(Mask used, int depth) {
    if (failed.count(used))
      return false;
    if (visits == budget) {
      state_limit = true;
      return false;
    }
    ++visits;
    if (depth && cut(depth) && !prefix(used, depth)) {
      failed.insert(used);
      return false;
    }
    if (depth == kmax) {
      for (int i = 0; i < n; ++i) {
        int j = hint[i];
        if (!(used & bit(j)))
          path[depth++] = j;
      }
      return true;
    }
    for (int k = depth + 1; k <= kmax; ++k) {
      if (cut(k) && !can_extend(used, depth, k)) {
        failed.insert(used);
        ++pruned;
        return false;
      }
    }
    for (int i = 0; i < n; ++i) {
      int j = hint[i];
      if (!(used & bit(j)) && (parent[j] & used) == parent[j]) {
        path[depth] = j;
        if (visit(used | bit(j), depth + 1))
          return true;
        if (state_limit)
          return false;
      }
    }
    failed.insert(used);
    return false;
  }

  // 1=feasible, 0=infeasible, -1=unknown.
  int solve(double r, bool direct) {
    std::iota(hint.begin(), hint.begin() + n, 0);
    low = high = hint;
    std::sort(hint.begin(), hint.begin() + n,
              [&](int i, int j) { return p[i] != p[j] ? p[i] > p[j] : i < j; });
    std::sort(high.begin(), high.begin() + n,
              [&](int i, int j) { return a[i] != a[j] ? a[i] > a[j] : i < j; });
    std::sort(low.begin(), low.begin() + n, [&](int i, int j) {
      return l[i] != l[j] ? l[i] < l[j] : (a[i] != a[j] ? a[i] < a[j] : i > j);
    });
    path = hint;
    if (validate())
      return 1;
    if (direct)
      return -1;
    if (r == 0.) {
      std::reverse_copy(low.begin(), low.begin() + n, path.begin());
      return validate() ? 1 : 0;
    }
    // At most k of the first k+s adjusted weights can be protected.
    // Even the best k lower weights must expose s at their weak end.
    for (int k = 1; k <= kmax; ++k)
      if (cut(k)) {
        double gap = 0;
        for (int s = 0; s < std::min(k, n - k); ++s) {
          gap += a[high[k + s]] - l[low[n - k + s]];
          if (gap > limit + guard) {
            ++pruned;
            return 0;
          }
        }
      }
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        if (l[j] >= l[i] && a[j] >= a[i] &&
            (l[j] != l[i] || a[j] != a[i] || j < i))
          parent[i] |= bit(j);
    init_dual();
    if (visit(0, 0)) {
      if (!validate())
        throw std::runtime_error("Internal certificate mismatch");
      return 1;
    }
    return state_limit ? -1 : 0;
  }
};

static py::tuple decide(const Vec &lo, const Vec &hi, const Vec &priority,
                        const Ind &cuts, double r, int budget, bool direct) {
  auto left = lo.unchecked<2>();
  auto right = hi.unchecked<2>();
  auto pref = priority.unchecked<2>();
  auto levels = cuts.unchecked<1>();
  auto q = left.shape(0), n = left.shape(1);
  if (n < 1 || n > N || right.shape(0) != q || right.shape(1) != n ||
      pref.shape(0) != q || pref.shape(1) != n || !(r >= 0 && r <= 1) ||
      budget < 1 || levels.size() == 0)
    throw std::invalid_argument("Check inputs to gate");
  Mask bits = 0;
  int last = 0;
  for (int i = 0; i < levels.size(); ++i) {
    int k = levels(i);
    if (k < 1 || k > n)
      throw std::invalid_argument("Bad view size");
    last = std::max(last, k);
    bits |= bit(k - 1);
  }
  Ind order({q, n}), stats({q, py::ssize_t(3)});
  auto o = order.mutable_unchecked<2>();
  auto info = stats.mutable_unchecked<2>();
  for (py::ssize_t t = 0; t < q; ++t) {
    Gate g{};
    g.n = n;
    g.cuts = bits;
    g.kmax = last;
    g.budget = budget;
    double base = 0, scale = 0;
    for (int i = 0; i < n; ++i) {
      auto l = left(t, i), u = right(t, i);
      if (!(l >= 0 && u >= l && std::isfinite(u) && std::isfinite(pref(t, i))))
        throw std::invalid_argument("Invalid interval or priority");
      g.l[i] = l;
      g.a[i] = l + (1 - r) * (u - l);
      g.p[i] = pref(t, i);
      base += l;
      scale = std::max(scale, u);
    }
    if (!(base > 0 && scale < std::numeric_limits<double>::max() / (4 * n)))
      throw std::invalid_argument(
          "Need finite total mass with a positive lower bound");
    g.limit = r * base;
    g.guard = 32 * n * n * std::numeric_limits<double>::epsilon() * scale;
    int status = g.solve(r, direct);
    for (int i = 0; i < n; ++i)
      o(t, i) = status == 1 ? g.path[i] : -1;
    info(t, 0) = status;
    info(t, 1) = g.visits;
    info(t, 2) = g.pruned;
  }
  return py::make_tuple(order, stats);
}
PYBIND11_MODULE(_viewplan, m) { m.def("decide", &decide); }
