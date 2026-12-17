// Robust comparison of nested displays with unscored alternatives in each
// region. Each call accepts a public geometry and paid observations only. See
// THEORY 803 to 806.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>
namespace py = pybind11;
namespace {
using Mass = std::int64_t;
using Wide = __int128;
using Pair = std::pair<int, int>;
template <class T> using Buf = py::array_t<T, py::array::c_style>;
using D = Buf<Mass>;
using I = Buf<int>;

void need(bool valid) {
  if (!valid)
    throw std::invalid_argument(
        "Check admissible intervals, weights, visits, target or limits");
}
struct Term {
  Pair span;
  Mass weight;
};
struct Alternative {
  std::vector<Pair> spans;
  Mass cap;
  Mass debit;
};
struct Point {
  int pos;
  Mass change;
  bool operator<(const Point &b) const { return pos < b.pos; }
};
struct Result {
  Mass value;
  std::vector<int> start;
  bool preferred(const Result &b) const {
    return value > b.value ||
           (value == b.value &&
            std::lexicographical_compare(start.rbegin(), start.rend(),
                                         b.start.rbegin(), b.start.rend()));
  }
};
struct Runs {
  std::vector<int> x;
  std::vector<Mass> v;
  int index(int a) const {
    return int(std::upper_bound(x.begin(), x.end(), a) - x.begin()) - 1;
  }
  int pick(int a, int b) const {
    int at = index(a);
    for (int i = at + 1; i < int(x.size()) && x[i] <= b; ++i)
      if (v[at] < v[i])
        at = i;
    return std::max(a, x[at]);
  }
  void integrate(std::vector<Point> &f, const Runs *last, int step) {
    std::sort(f.begin(), f.end());
    x.reserve(f.size());
    v.reserve(f.size());
    std::vector<int> q;
    Mass level = 0;
    int head = 0, next = 0;
    if (last)
      q.reserve(last->x.size());
    for (std::size_t k = 0; k < f.size();) {
      int a = f[k].pos;
      do {
        level += f[k].change;
        ++k;
      } while (k < f.size() && a == f[k].pos);
      x.push_back(a);
      Mass credit = level;
      if (last) {
        while (next < int(last->x.size()) && last->x[next] <= a + step) {
          while (int(q.size()) > head && last->v[q.back()] < last->v[next])
            q.pop_back();
          q.push_back(next++);
        }
        while (head < int(q.size()) && q[head] + 1 < int(last->x.size()) &&
               last->x[q[head] + 1] <= a)
          ++head;
        need(head < int(q.size()));
        credit += last->v[q[head]];
      }
      v.push_back(credit);
    }
  }
};

// A sublist of inclusion-minimal intervals has strictly increasing right
// endpoints. The original full list is retained since the reference stratifies
// alternatives afresh.
std::vector<Pair> minimal(const std::vector<Pair> &a) {
  std::vector<Pair> keep;
  for (auto p : a) {
    while (!keep.empty() && p.second <= keep.back().second)
      keep.pop_back();
    if (keep.empty() || keep.back().first != p.first)
      keep.push_back(p);
  }
  return keep;
}

struct Case {
  int n, m, l;
  std::vector<int> width;
  std::vector<Mass> cap;
  std::vector<std::vector<Pair>> legal, small;
  std::vector<bool> paid;
  std::vector<Term> known;
  Case(int words, const I &widths, const I &ranges, const I &offsets,
       const D &limits)
      : n(words) {
    need(n >= 1 && n <= 100000000 && widths.ndim() == 1 && widths.size() > 0 &&
         widths.size() <= 64);
    need(limits.ndim() == 1 && limits.size() > 0 && limits.size() <= 100000);
    need(ranges.ndim() == 2 && ranges.shape(1) == 2 &&
         ranges.shape(0) <= 10000000);
    need(offsets.ndim() == 1 && offsets.size() == limits.size() + 1 &&
         offsets.data()[0] == 0 &&
         offsets.data()[limits.size()] == ranges.shape(0));
    m = int(limits.size());
    l = int(widths.size());
    width.assign(widths.data(), widths.data() + l);
    cap.assign(limits.data(), limits.data() + m);
    for (int i = 0; i < l; ++i)
      need(width[i] > 0 && width[i] <= n && (!i || width[i] > width[i - 1]));
    Wide total = 0;
    paid.assign(m, false);
    for (int j = 0; j < m; ++j) {
      need(cap[j] >= 0);
      total += cap[j];
      int a = offsets.data()[j], b = offsets.data()[j + 1];
      need(0 <= a && a <= b && b <= ranges.shape(0));
      std::vector<Pair> v;
      v.reserve(b - a);
      for (int i = a; i < b; ++i) {
        auto p = ranges.data(i);
        need(0 <= p[0] && p[0] < p[1] && p[1] <= n);
        v.emplace_back(p[0], p[1]);
      }
      if (!std::is_sorted(v.begin(), v.end()))
        std::sort(v.begin(), v.end());
      small.push_back(minimal(v));
      legal.push_back(std::move(v));
    }
    // Every intermediate term is bounded by the aggregate mass times depths and
    // denominator.
    need(total * l * 1000 <= (Wide(1) << 61));
  }
  void reveal(int j, const I &spans, const D &reward) {
    need(0 <= j && j < m && !paid[j]);
    need(spans.ndim() == 2 && spans.shape(1) == 2 && reward.ndim() == 1 &&
         spans.shape(0) == reward.size() && reward.size() <= 1000000);
    std::vector<Term> more;
    Wide sum = 0;
    for (int i = 0; i < int(reward.size()); ++i) {
      const auto v = reward.data()[i];
      need(v >= 0);
      sum += v;
      auto p = spans.data(i);
      Pair t{p[0], p[1]};
      need(std::binary_search(legal[j].begin(), legal[j].end(), t));
      if (v)
        more.push_back({t, v});
    }
    need(sum <= cap[j]);
    known.insert(known.end(), more.begin(), more.end());
    paid[j] = true;
  }
  int coverage(Pair t, const std::vector<int> &x) const {
    for (int i = 0; i < l; ++i)
      if (x[i] <= t.first && t.second <= x[i] + width[i])
        return l - i;
    return 0;
  }
  std::vector<Mass> gains(const std::vector<int> &x) const {
    std::vector<Mass> out(l, 0);
    for (auto t : known) {
      int h = coverage(t.span, x);
      for (int k = l - h; k < l; ++k)
        out[k] += t.weight;
    }
    return out;
  }
  using Events = std::vector<std::vector<Point>>;
  Events start(int p) const {
    Events evt(l);
    for (int i = 0; i < l; ++i) {
      auto &e = evt[i];
      e.push_back({0, 0});
      for (auto t : known) {
        if (t.span.second - t.span.first > width[i])
          continue;
        e.push_back({std::max(0, t.span.second - width[i]), p * t.weight});
        if (t.span.first < n - width[i])
          e.push_back({t.span.first + 1, -p * t.weight});
      }
    }
    return evt;
  }
  void add(Events &e, const Alternative &a) const {
    for (int i = 0; i < l; ++i) {
      // Union of acceptable starts with identical endpoints retained for
      // sliding maxima.
      int last = -2;
      auto &f = e[i];
      for (auto s : a.spans) {
        if (s.second - s.first > width[i])
          continue;
        int u = std::max(0, s.second - width[i]),
            v = std::min(n - width[i], s.first);
        if (last >= 0 && last < n - width[i])
          f.push_back({last + 1, u > last + 1 ? -a.cap : 0});
        f.push_back({u, u > last + 1 ? a.cap : 0});
        last = v;
      }
      if (last >= 0 && last < n - width[i])
        f.push_back({last + 1, -a.cap});
    }
  }
  Result maximize(Events &e, Mass penalty) const {
    std::vector<Runs> table(l);
    for (int i = 0; i < l; ++i)
      table[i].integrate(e[i], i ? &table[i - 1] : nullptr,
                         i ? width[i] - width[i - 1] : 0);
    std::vector<int> pos(l);
    pos.back() = table.back().pick(0, n - width.back());
    for (int i = l - 2; i >= 0; --i)
      pos[i] = table[i].pick(pos[i + 1], pos[i + 1] + width[i + 1] - width[i]);
    Mass gain = table.back().v[table.back().index(pos.back())];
    return {gain - penalty, std::move(pos)};
  }
  py::tuple incumbent() const {
    auto e = start(1);
    auto u = maximize(e, 0);
    return py::make_tuple(u.start, gains(u.start));
  }
  py::tuple judge(const std::vector<int> &x, int p, int q, int budget) const {
    bool scores = x.empty();
    need(1 <= p && p <= q && q <= 1000 && budget >= 1);
    if (scores)
      need(p == 1 && q == 1);
    else {
      need(int(x.size()) == l);
      for (int i = 0; i < l; ++i) {
        need(0 <= x[i] && x[i] <= n - width[i]);
        if (i)
          need(x[i] <= x[i - 1] && x[i - 1] + width[i - 1] <= x[i] + width[i]);
      }
    }
    Events e = start(p);
    std::vector<std::vector<Alternative>> vary;
    int visits = 1;
    Mass base = 0;
    if (!scores)
      for (auto v : gains(x))
        base += q * v;
    for (int j = 0; j < m; ++j) {
      if (paid[j] || cap[j] == 0 || legal[j].empty())
        continue;
      Mass price = cap[j] * p;
      if (scores || legal[j].back().first < x.back() ||
          legal[j].front().first >= x.back() + width.back()) {
        add(e, {small[j], price, 0});
        continue;
      }
      std::vector<std::vector<Pair>> groups(l);
      for (auto t : legal[j]) {
        int h = coverage(t, x);
        if (h < l)
          groups[h].push_back(t);
      }
      std::vector<Alternative> choices;
      choices.push_back({minimal(groups[0]), price, 0});
      for (int h = 1; h < l && h * q < l * p; ++h) {
        // Even the earliest possible fit must cover more than h*q/p widths.
        int w = width[l - 1 - h * q / p];
        if (std::any_of(groups[h].begin(), groups[h].end(),
                        [=](Pair a) { return a.second - a.first <= w; }))
          choices.push_back({minimal(groups[h]), price, cap[j] * h * q});
      }
      if (choices.size() == 1)
        add(e, choices.front());
      else {
        need(visits <= budget / int(choices.size()));
        visits *= int(choices.size());
        vary.push_back(std::move(choices));
      }
    }
    Result best{std::numeric_limits<Mass>::min(), {}};
    for (int k = 0; k < visits; ++k) {
      auto ev = e;
      int id = k;
      Mass debit = base;
      for (const auto &options : vary) {
        const auto &use = options[id % options.size()];
        id /= int(options.size());
        add(ev, use);
        debit += use.debit;
      }
      auto candidate = maximize(ev, debit);
      if (candidate.preferred(best))
        best = std::move(candidate);
    }
    std::vector<Mass> improvement(m);
    Mass test = -base;
    for (auto v : gains(best.start))
      test += p * v;
    for (int j = 0; j < m; ++j)
      if (!paid[j] && cap[j]) {
        int profit = 0;
        const auto &list = scores ? small[j] : legal[j];
        for (auto t : list) {
          int y = coverage(t, best.start);
          if (y > 0)
            profit =
                std::max(profit, p * y - (scores ? 0 : q * coverage(t, x)));
        }
        improvement[j] = cap[j] * profit;
        test += improvement[j];
      }
    need(test == best.value);
    return py::make_tuple(best.start, best.value, improvement, visits,
                          gains(best.start));
  }
};
} // namespace
PYBIND11_MODULE(_veto, m) {
  py::class_<Case>(m, "Query")
      .def(py::init<int, const I &, const I &, const I &, const D &>())
      .def("reveal", &Case::reveal)
      .def("incumbent", &Case::incumbent)
      .def("judge", &Case::judge);
}
