// Enclose expected maxima of up to eight independent likelihood ratios.
// See THEORY §§851-854. All posterior arrays refer to the current decision
// only.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace {
using D = py::array_t<double, py::array::c_style>;
using I = py::array_t<long long>;
constexpr int M = 8;
using Row = std::array<double, M + 1>;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double guard = 2.e-10;

void require(bool ok) {
  if (!ok)
    throw std::invalid_argument("Check posterior and observation law");
}

struct Stats {
  long long probes = 0, comparisons = 0, events = 0;
  int panels = 0, extra = 0;
  bool fallback = false;
};

struct Marginal {
  double s, c;
};
struct Law {
  int m;
  double signal;
  std::vector<double> likelihood, null, tail, alt;
  Law(const D &q, double delta)
      : m(int(q.size())), signal(delta), likelihood(m), null(m), tail(m + 1),
        alt(m + 1) {
    require(q.ndim() == 1 && m >= 0 && m <= 4096 && signal > 0 && signal <= 4.);
    if (!m)
      return;
    const auto p = q.data();
    for (int j = m - 1; j >= 0; --j) {
      require(p[j] > 0.);
      null[j] = p[j];
      tail[j] = tail[j + 1] + p[j];
      alt[j] = alt[j + 1] + p[m - 1 - j];
      likelihood[j] = p[m - 1 - j] / p[j];
      require(std::isfinite(likelihood[j]) &&
              (j == m - 1 || likelihood[j] <= likelihood[j + 1]));
    }
    require(std::abs(tail[0] - 1.) < 2e-12 && std::abs(alt[0] - 1.) < 2e-12);
  }

  Marginal evaluate(double x, double p, Stats &stats) const {
    // At a finite atom take the survival to its right.
    ++stats.probes;
    if (p == 0. || x == inf)
      return {0., 0.};
    if (x == 0.)
      return {1., p};
    double s, a;
    if (m) {
      int first = 0, high = m;
      while (first < high) {
        ++stats.comparisons;
        int j = (first + high) / 2;
        if (p * likelihood[j] <= x)
          first = j + 1;
        else
          high = j;
      }
      s = tail[first];
      a = alt[first];
    } else {
      constexpr double scale = 0.70710678118654752440;
      double z = std::log(x / p) / signal;
      s = .5 * std::erfc((z + signal * .5) * scale);
      a = .5 * std::erfc((z - signal * .5) * scale);
    }
    return {std::min(1., s), std::max(0., p * a - x * s)};
  }
};

struct Node {
  double t;
  Row s{}, c{};
};

struct Slice {
  int a, b;
  Row lower{}, upper{};
};

struct Task {
  const Law &law;
  const double *p;
  int n;
  Row b{};
  double price;
  Stats stats;
  std::vector<Node> nodes;
  std::vector<Slice> slices;

  Task(const Law &distribution, const double *prior, int count, double known,
       double credit, double fee)
      : law(distribution), p(prior), n(count), price(fee) {
    double sum = known;
    require(known >= 0. && known <= 1.);
    for (int i = 0; i <= n; ++i) {
      require(p[i] >= 0. && p[i] <= 1. && (!i || p[i] <= p[i - 1]));
      sum += p[i];
      b[i] = std::max(known, credit * p[i]);
    }
    require(sum <= 1. + 1e-10);
  }

  int choose(const Row &v) const {
    double best = v[0];
    for (int k = 1; k <= n; ++k)
      best = std::max(best, v[k] - price * k);
    for (int k = 0; k <= n; ++k)
      if (v[k] - price * k >= best - 1.e-14)
        return k;
    throw std::runtime_error("No maximizer");
  }

  Row merge() {
    // Exact descending k-way merge, discarding the tail below all outside
    // options.
    require(law.m > 0);
    Row v = b;
    if (n == 1) {
      v[1] += law.evaluate(b[1], p[0], stats).c;
      return v;
    }
    std::array<int, M> at;
    Row next{}, cdf{};
    for (int i = 0; i < n; ++i) {
      at[i] = law.m - 1;
      next[i] = p[i] * law.likelihood[at[i]];
      cdf[i] = 1.;
    }
    for (;;) {
      int r = 0;
      for (int i = 1; i < n; ++i)
        if (next[i] > next[r])
          r = i;
      double top = next[r];
      if (top <= b[n])
        break;
      ++stats.events;
      double mass = law.null[at[r]];
      for (int i = 0; i < r; ++i)
        mass *= cdf[i];
      for (int k = r + 1; k <= n; ++k) {
        if (top > b[k])
          v[k] += mass * (top - b[k]);
        if (k < n)
          mass *= cdf[k];
      }
      --at[r];
      int j = at[r];
      // The alternative tail is the reversed null CDF.
      cdf[r] = law.alt[law.m - j - 1];
      next[r] = (j < 0) ? -1. : p[r] * law.likelihood[j];
    }
    return v;
  }

  int node(double t) {
    Node x{t};
    if (t != inf) {
      for (int i = 0; i < n; ++i) {
        auto z = law.evaluate(t, p[i], stats);
        x.s[i] = z.s;
        x.c[i] = z.c;
      }
    }
    nodes.push_back(x);
    return int(nodes.size()) - 1;
  }

  Slice enclose(int left, int right) {
    ++stats.panels;
    Slice gap{left, right};
    const auto &l = nodes[left];
    const auto &r = nodes[right];
    require(l.t < r.t);
    const bool tail = r.t == inf;
    const double d = tail ? 0. : r.t - l.t;
    Row extra{}, length{};
    std::array<int, M> order{};
    double low_base = 0., high = 0.;
    for (int i = 0; i < n; ++i) {
      const double larger = l.s[i], smaller = r.s[i];
      require(larger >= smaller);
      const double increment =
          std::clamp(l.c[i] - r.c[i], d * smaller, tail ? inf : d * larger);
      const double step = larger - smaller;
      extra[i] = std::max(0., increment - d * smaller);
      length[i] = step > 0. ? extra[i] / step : 0.;
      int j = i;
      while (j > 0 && length[order[j - 1]] < length[i]) {
        order[j] = order[j - 1];
        --j;
      }
      order[j] = i;
      if (tail)
        high += increment;
      else
        high += increment * std::max(0., 1. - high / d);
      low_base += smaller * (1. - low_base);
      int k = i + 1;
      if (b[k] > l.t)
        continue;
      // The integral over the interval of the largest allowed overlap.
      // Later, smaller pulses contribute only their baseline until added.
      double low = d * low_base, weight = 1.;
      Row after{};
      after[k] = 1.;
      for (int a = k - 1; a > 0; --a)
        after[a] = after[a + 1] * (1. - r.s[order[a]]);
      for (int a = 0; a < k; ++a) {
        int which = order[a];
        low += weight * extra[which] * after[a + 1];
        weight *= 1. - l.s[which];
      }
      require(std::isfinite(low) && std::isfinite(high) &&
              low <= high + 2.e-12);
      gap.lower[k] = std::min(low, high);
      gap.upper[k] = std::max(low, high);
    }
    return gap;
  }

  std::pair<Row, Row> resolve(int budget) {
    nodes.reserve(16);
    slices.reserve(16);
    int last = node(b[n]);
    for (int k = n - 1; k >= 1; --k)
      if (b[k] > b[k + 1]) {
        int j = node(b[k]);
        slices.push_back(enclose(last, j));
        last = j;
      }
    int end = node(inf);
    slices.push_back(enclose(last, end));
    for (;;) {
      Row lower = b, upper = b;
      for (const auto &s : slices)
        for (int j = 1; j <= n; ++j) {
          lower[j] += s.lower[j];
          upper[j] += s.upper[j];
        }
      int best = choose(lower);
      int rival = best == 0 ? 1 : 0;
      for (int k = 0; k <= n; ++k)
        if (k != best && upper[k] - k * price > upper[rival] - rival * price)
          rival = k;
      if (lower[best] - price * best > upper[rival] - price * rival + guard)
        return {lower, upper};
      if (stats.extra >= budget) {
        stats.fallback = true;
        return {lower, upper};
      }
      int pick = -1;
      double largest = 0.;
      for (size_t j = 0; j < slices.size(); ++j) {
        const auto &s = slices[j];
        double w =
            (s.upper[best] - s.lower[best]) + (s.upper[rival] - s.lower[rival]);
        if (w > largest) {
          largest = w;
          pick = int(j);
        }
      }
      if (pick < 0) {
        stats.fallback = true;
        return {lower, upper};
      }
      int a = slices[pick].a, c = slices[pick].b;
      double l = nodes[a].t, r = nodes[c].t;
      double t = r == inf ? l + std::max(l, p[0]) : l + .5 * (r - l);
      if (!(l < t && t < r)) {
        stats.fallback = true;
        return {lower, upper};
      }
      int mid = node(t);
      ++stats.extra;
      slices[pick] = enclose(a, mid);
      slices.push_back(enclose(mid, c));
    }
  }
};

py::tuple run(const D &pending, const D &paid, const D &q, double signal,
              double credit, double price, int budget, bool exact) {
  require(pending.ndim() == 2 && paid.ndim() == 1 &&
          paid.size() == pending.shape(0) && paid.size() > 0 &&
          paid.size() <= 1000000 && pending.shape(1) >= 2 &&
          pending.shape(1) <= M + 1 && q.ndim() == 1 && q.size() <= 4096 &&
          (!exact || q.size() > 0) && credit >= 0 && credit <= 1 &&
          std::isfinite(price) && price >= 0. && price <= 1. && budget >= 0 &&
          budget <= 2048);
  const int n = int(pending.shape(1)) - 1;
  Law law(q, signal);
  D lower({pending.shape(0), pending.shape(1)});
  D upper({pending.shape(0), pending.shape(1)});
  I info({pending.shape(0), py::ssize_t(7)});
  for (py::ssize_t i = 0; i < paid.size(); ++i) {
    Task t(law, pending.data(i), n, paid.data()[i], credit, price);
    Row lo, hi;
    int decision;
    if (exact) {
      lo = hi = t.merge();
      decision = t.choose(lo);
    } else {
      auto pair = t.resolve(budget);
      lo = pair.first;
      hi = pair.second;
      if (t.stats.fallback)
        decision = law.m ? t.choose(t.merge()) : -1;
      else
        decision = t.choose(lo);
    }
    for (int k = 0; k <= n; ++k) {
      lower.mutable_data(i)[k] = lo[k];
      upper.mutable_data(i)[k] = hi[k];
    }
    auto &s = t.stats;
    auto out = info.mutable_data(i);
    out[0] = decision;
    out[1] = s.fallback;
    out[2] = s.extra;
    out[3] = s.panels;
    out[4] = s.probes;
    out[5] = s.comparisons;
    out[6] = s.events;
  }
  return py::make_tuple(lower, upper, info);
}
} // namespace

PYBIND11_MODULE(_alder, m) {
  m.def("run", &run, py::arg("pending").noconvert(),
        py::arg("paid").noconvert(), py::arg("null").noconvert(),
        py::arg("signal"), py::arg("credit"), py::arg("price"),
        py::arg("budget"), py::arg("exact"));
}
