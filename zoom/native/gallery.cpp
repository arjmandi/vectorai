// Solve the entire price path of a chain with pair discounts. Rational
// crossings are compared without division, including at a simultaneous merge.
#include <algorithm>
#include <cstdint>
#include <deque>
#include <limits>
#include <numeric>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>

namespace gallery {
namespace py = pybind11;
using I = std::int64_t;
using Wide = __int128;
using A = py::array_t<I, py::array::c_style>;
using Bits = py::array_t<std::uint8_t, py::array::c_style>;
using std::invalid_argument;
using std::vector;
constexpr I safe = (I)1 << 60;

struct Ratio {
  I p, q;
  bool operator<(const Ratio &other) const {
    return (Wide)p * other.q < (Wide)other.p * q;
  }
};

struct Line {
  I m, c; // m * coordinate - c
  void add(Line change) {
    m += change.m;
    c += change.c;
  }
  Line reverse() const { return {-m, -c}; }
  Ratio crossing(I target = 0) const {
    if (m <= 0)
      throw std::logic_error("Lost strict increase");
    return {c + target, m};
  }
  Ratio bend() const {
    if (!m)
      throw std::logic_error("Empty hinge");
    return m > 0 ? Ratio{c, m} : Ratio{-c, -m};
  }
};

struct Chain {
  int n;
  const I *gain, *cost, *rebate;

  Chain(const A &w, const A &c, const A &b) {
    if (w.ndim() != 1 || c.ndim() != 1 || b.ndim() != 1 || w.size() > 20000000 ||
        w.size() != c.size() || w.size() != b.size())
      throw invalid_argument("Equal vector dimensions required");
    n = (int)w.size();
    gain = w.data();
    cost = c.data();
    rebate = b.data();
    Wide total = 0;
    for (int i = 0; i < n; ++i) {
      if (gain[i] <= 0 || cost[i] <= 0 || rebate[i] < 0 ||
          rebate[i] >= cost[i] || (!i && rebate[i]) ||
          (i && rebate[i] >= cost[i - 1]))
        throw invalid_argument("Nonpositive gain or impossible link");
      total += (Wide)gain[i] + cost[i] + rebate[i];
    }
    if (total > safe)
      throw invalid_argument("Rescale units before solving");
  }
};

py::dict path(const A &w, const A &c, const A &b) {
  Chain a(w, c, b);
  int n = a.n;
  A switches({n, 2});
  auto out = switches.mutable_unchecked<2>();
  // At i remember just the two possible switching times according to
  // whether its successor enters. The output holds the upper time on the way in.
  vector<Ratio> low(n);
  std::deque<Line> changes;
  int peak = 0, added = 0, removed = 0;
  for (int i = 0; i < n; ++i) {
    Line left{a.gain[i], a.cost[i]};
    Line right{left.m, left.c - a.rebate[i]};
    I t = i + 1 == n ? 0 : a.rebate[i + 1];
    // Clip the strictly increasing conditional difference to [-t,0].
    while (!changes.empty() && !(left.crossing(-t) < changes.front().bend())) {
      left.add(changes.front());
      changes.pop_front();
      ++removed;
    }
    while (!changes.empty() && !(changes.back().bend() < right.crossing())) {
      right.add(changes.back().reverse());
      changes.pop_back();
      ++removed;
    }
    Ratio u = left.crossing(-t), v = right.crossing();
    if (u.p <= 0 || v < u)
      throw std::logic_error("Invalid threshold");
    low[i] = u;
    out(i, 0) = v.p;
    out(i, 1) = v.q;
    if (t) {
      changes.push_front({left.m, left.c - t});
      changes.push_back(right.reverse());
      added += 2;
      peak = std::max(peak, (int)changes.size());
    } else if (!changes.empty() || u < v)
      throw std::logic_error("Did not reset a disconnected component");
  }
  // If the successor first turns on at q, use the median of u, v and q.
  Ratio q{0, 1};
  for (int i = n - 1; i >= 0; --i) {
    Ratio v{out(i, 0), out(i, 1)};
    q = q < low[i] ? low[i] : v < q ? v : q;
    out(i, 0) = q.p;
    out(i, 1) = q.q;
  }
  py::dict answer;
  answer["release"] = switches;
  answer["peak"] = peak;
  answer["insertions"] = added;
  answer["deletions"] = removed;
  return answer;
}

void valid(const A &x) {
  if (x.ndim() != 2 || x.shape(1) != 2 || x.shape(0) > 20000000)
    throw invalid_argument("Expected pairs of integers");
  for (int j = 0; j < (int)x.shape(0); ++j) {
    auto u = x.data() + 2 * j;
    if (u[0] < 0 || u[1] <= 0)
      throw invalid_argument("Expected a nonnegative rational");
  }
}

py::tuple sequence(const A &x) {
  valid(x);
  int n = (int)x.shape(0);
  auto at = [&](int i) -> Ratio {
    const auto *v = x.data() + 2 * i;
    return {v[0], v[1]};
  };
  py::array_t<int> order(n), group(n);
  auto *o = order.mutable_data();
  auto *g = group.mutable_data();
  std::iota(o, o + n, 0);
  if (n)
    std::sort(o, o + n, [&](int i, int j) {
      auto a = at(i), b = at(j);
      return a < b || (!(b < a) && i < j);
    });
  for (int j = 0; j < n; ++j)
    g[j] = !j ? 0 : g[j - 1] + (at(o[j - 1]) < at(o[j]));
  return py::make_tuple(order, group);
}

Bits masks(int n, int k) {
  if ((I)n * k > 32000000)
    throw invalid_argument("Use smaller batches");
  return Bits({k, n});
}

// Independent two-state prefix recursion with exact max-product traceback.
Bits point(const A &w, const A &c, const A &b, const A &x) {
  Chain a(w, c, b);
  valid(x);
  int n = a.n, k = (int)x.shape(0);
  Bits out = masks(n, k);
  auto result = out.mutable_unchecked<2>();
  vector<unsigned char> trace(n);
  auto pars = x.unchecked<2>();
  for (int j = 0; j < k; ++j) {
    Wide p = pars(j, 0), q = pars(j, 1);
    Wide absent = 0, present = 0;
    for (int i = 0; i < n; ++i) {
      Wide together = present + a.rebate[i] * q;
      trace[i] = (present >= absent) | ((together >= absent) << 1);
      Wide next = std::max(absent, together) + p * a.gain[i] - q * a.cost[i];
      absent = std::max(absent, present);
      present = next;
    }
    int use = present >= absent;
    for (int i = n - 1; i >= 0; --i) {
      result(j, i) = (std::uint8_t)use;
      use = (trace[i] >> use) & 1;
    }
  }
  return out;
}

Bits view(const A &r, const A &x) {
  valid(r);
  valid(x);
  int n = (int)r.shape(0), k = (int)x.shape(0);
  Bits out = masks(n, k);
  auto y = out.mutable_unchecked<2>();
  auto a = r.unchecked<2>(), b = x.unchecked<2>();
  for (int j = 0; j < k; ++j) {
    Wide p = b(j, 0), q = b(j, 1);
    for (int i = 0; i < n; ++i)
      y(j, i) = (std::uint8_t)(a(i, 0) * q <= p * a(i, 1));
  }
  return out;
}
} // namespace gallery

PYBIND11_MODULE(_gallery, m) {
  m.def("path", &gallery::path);
  m.def("sequence", &gallery::sequence);
  m.def("point", &gallery::point);
  m.def("view", &gallery::view);
}
