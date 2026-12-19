// An integer price field on the distinct endpoints of weighted intervals.
// The recurrence and the cost of the full tree are in THEORY.md §§798-800.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace {
using I = std::int64_t;
using Z = __int128;
using Buf = py::array_t<I, py::array::c_style>;
constexpr I MAXIMUM = I(1) << 60;
void check(bool ok) {
  if (!ok)
    throw std::invalid_argument(
        "Check interval geometry, mass, or price identity");
}

struct Span {
  int a, b;
  I mass;
};
struct Cell {
  int id;
  I cost;
};
struct Job {
  std::vector<Span> atoms;
  std::vector<Cell> sites;
  int level = 1;
  Z ancestor = -1, parent = -1;
};
struct Counters {
  I calls = 0, depth = 0, terminal = 0, splits = 0, cells = 0, events = 0;
  I visits = 0, erased = 0, tests = 0, paths = 0;
  I limit = 1;
  int depthLimit(Z value) const {
    int b = 3;
    while (value >= 4) {
      b += 2;
      value /= 4;
    }
    return b;
  }
};

// Erasing i merges its block with the block of i+1. Each block consists
// of erased starts followed by its one live successor (possibly a sentinel).
struct Records {
  struct Node {
    int parent, count, lo, hi;
  };
  std::vector<Node> groups;
  std::vector<Z> delta;
  void reset(int n) {
    groups.resize(n + 1);
    delta.resize(n);
    for (int i = 0; i <= n; ++i)
      groups[i] = {i, 1, i, i};
  }
  int find(int x) {
    while (groups[x].parent != x) {
      groups[x].parent = groups[groups[x].parent].parent;
      x = groups[x].parent;
    }
    return x;
  }
  void erase(int x, Counters &t) {
    int i = find(x), j = find(x + 1);
    check(i != j && groups[i].hi == x && groups[j].lo == x + 1);
    if (groups[i].count < groups[j].count)
      std::swap(i, j);
    groups[j].parent = i;
    groups[i].count += groups[j].count;
    groups[i].lo = std::min(groups[i].lo, groups[j].lo);
    groups[i].hi = std::max(groups[i].hi, groups[j].hi);
    t.erased++;
  }
  int after(int x) { return groups[find(x + 1)].hi; }
  int last(int sentinel) { return groups[find(sentinel)].lo - 1; }
};

struct Work {
  Records live;
  std::vector<int> head, next, prev, count;
  std::vector<Z> sum;
  std::vector<I> prefix;

  Z price(const Job &p, I C, I W, bool quadratic, Counters &stats) {
    int n = int(p.sites.size());
    head.assign(n + 1, -1);
    next.resize(p.atoms.size());
    count.assign(n + 1, 0);
    prev.assign(n + 1, -1);
    prefix.resize(n + 1);
    prefix[0] = 0;
    for (int i = 0; i < n; ++i)
      prefix[i + 1] = prefix[i] + p.sites[i].cost;
    check(prefix[n] == C);
    for (int i = 0; i < int(p.atoms.size()); ++i) {
      auto &k = p.atoms[i];
      next[i] = head[k.b];
      head[k.b] = i;
    }
    if (quadratic)
      sum.assign(n, 0);
    else
      live.reset(n);
    Z high = 0, value = 0;
    // At r put the start at r-1 on the list, then close each phrase at r.
    for (int r = 1; r <= n; ++r) {
      Z start = value + Z(W) * prefix[r - 1];
      check(start >= high);
      if (quadratic)
        sum[r - 1] = start;
      else {
        live.delta[r - 1] = start - high;
        if (r > 1 && start == high)
          live.erase(r - 1, stats);
        high = start;
      }
      for (int j = head[r]; j != -1; j = next[j]) {
        auto &e = p.atoms[j];
        Z extra = Z(e.mass) * C;
        if (quadratic) {
          for (int l = 0; l <= e.a; ++l)
            sum[l] += extra;
          stats.visits += e.a + 1;
        } else {
          // Active intercepts increase strictly with start. Prefix addition
          // can destroy only successive records immediately after e.a.
          while (true) {
            int k = live.after(e.a);
            stats.visits++;
            if (k == r) {
              high += extra;
              break;
            }
            check(k < r && live.delta[k] > 0);
            if (live.delta[k] > extra) {
              live.delta[k] -= extra;
              break;
            }
            extra -= live.delta[k];
            live.erase(k, stats);
          }
        }
      }
      int best;
      if (quadratic) {
        best =
            int(std::max_element(sum.begin(), sum.begin() + r) - sum.begin());
        high = sum[best];
        stats.visits += r;
      } else
        best = live.last(r);
      check(best >= 0 && best < r);
      Z proposal = high - Z(W) * prefix[r];
      if (proposal > value) {
        value = proposal;
        prev[r] = best;
      }
    }
    for (int r = n; r > 0;) {
      const int l = prev[r];
      if (l < 0) {
        --r;
        continue;
      }
      for (int k = l; k < r; ++k)
        count[k + 1] = 1;
      r = l;
    }
    std::partial_sum(count.begin(), count.end(), count.begin());
    return value;
  }
};

struct Rate {
  I lo, hi, num = 0, den = 0;
};

void calculate(Job root, std::vector<Rate> &rows, bool quadratic,
               Counters &stats) {
  Work engine;
  std::vector<Job> jobs;
  jobs.emplace_back(std::move(root));
  while (!jobs.empty()) {
    Job q = std::move(jobs.back());
    jobs.pop_back();
    I C = 0, W = 0;
    for (const auto &s : q.sites)
      C += s.cost;
    for (const auto &a : q.atoms)
      W += a.mass;
    check(C > 0 && W > 0);
    const int n = int(q.sites.size());
    stats.calls++;
    stats.depth = std::max<I>(stats.depth, q.level);
    stats.cells += n;
    stats.events += q.atoms.size();
    if (q.level == 1)
      stats.limit = stats.depthLimit(Z(C) * W);
    Z potential = n == 1 ? 0 : engine.price(q, C, W, quadratic, stats);
    check(potential >= 0 && potential <= Z(C) * W && q.level <= stats.limit);
    if (q.ancestor >= 0) {
      check(4 * potential <= q.ancestor);
      stats.tests++;
    }
    if (potential == 0) {
      stats.terminal++;
      auto g = std::gcd(C, W);
      for (const auto &site : q.sites) {
        auto &row = rows[site.id];
        check(row.den == 0);
        row.num = W / g;
        row.den = C / g;
      }
      continue;
    }
    auto &pos = engine.count;
    check(pos[n] > 0 && pos[n] < n);
    Job first, second;
    first.level = second.level = q.level + 1;
    first.ancestor = second.ancestor = q.parent;
    first.parent = second.parent = potential;
    first.sites.reserve(pos[n]);
    second.sites.reserve(n - pos[n]);
    I charge = 0, mass = 0;
    for (int i = 0; i < n; ++i) {
      auto s = q.sites[i];
      if (pos[i + 1] > pos[i]) {
        first.sites.push_back(s);
        charge += s.cost;
      } else
        second.sites.push_back(s);
    }
    for (auto &e : q.atoms) {
      int a = pos[e.a], b = pos[e.b];
      if (b - a == e.b - e.a) {
        first.atoms.push_back({a, b, e.mass});
        mass += e.mass;
      } else
        second.atoms.push_back({e.a - a, e.b - b, e.mass});
    }
    check(Z(mass) * C - Z(charge) * W == potential);
    stats.splits++;
    jobs.emplace_back(std::move(second));
    jobs.emplace_back(std::move(first));
  }
  if (!quadratic)
    check(stats.visits <= stats.erased + stats.events &&
          stats.erased <= stats.cells);
}

py::tuple build(Buf coords, Buf weights, bool quadratic) {
  check(coords.ndim() == 2 && coords.shape(1) == 2 && weights.ndim() == 1 &&
        coords.shape(0) == weights.size() && weights.size() <= 10000000);
  const int m = int(weights.size());
  std::vector<I> x;
  Z all = 0;
  x.reserve(2 * m);
  for (int j = 0; j < m; ++j) {
    I l = coords.data(j)[0], r = coords.data(j)[1], w = weights.data()[j];
    check(0 <= l && l < r && r <= MAXIMUM && w >= 0);
    all += w;
    if (w > 0) {
      x.push_back(l);
      x.push_back(r);
    }
  }
  check(all <= MAXIMUM);
  std::sort(x.begin(), x.end());
  x.erase(std::unique(x.begin(), x.end()), x.end());
  const int s = int(x.size());
  std::vector<int> changes(s), index(s);
  Job root;
  for (int j = 0; j < m; ++j) {
    const I *p = coords.data(j);
    I w = weights.data()[j];
    if (!w)
      continue;
    int a = int(std::lower_bound(x.begin(), x.end(), p[0]) - x.begin());
    int b = int(std::lower_bound(x.begin(), x.end(), p[1]) - x.begin());
    changes[a]++;
    changes[b]--;
    root.atoms.push_back({a, b, w});
  }
  std::vector<Rate> rows;
  int active = 0;
  for (int j = 0; j < s; ++j) {
    index[j] = int(rows.size());
    active += changes[j];
    if (active > 0) {
      check(j + 1 < s);
      root.sites.push_back({int(rows.size()), x[j + 1] - x[j]});
      rows.push_back({x[j], x[j + 1]});
    }
  }
  check(active == 0);
  for (auto &v : root.atoms) {
    v.a = index[v.a];
    v.b = index[v.b];
    check(v.a < v.b);
  }
  Counters stats;
  if (!rows.empty())
    calculate(std::move(root), rows, quadratic, stats);
  // An exact descending price, then first source coordinate, defines all ties.
  std::sort(rows.begin(), rows.end(), [](auto a, auto b) {
    Z diff = Z(a.num) * b.den - Z(b.num) * a.den;
    return diff ? diff > 0 : a.lo < b.lo;
  });
  Buf out({int(rows.size()), 4});
  for (int j = 0; j < int(rows.size()); ++j) {
    auto r = rows[j];
    check(r.den > 0 && r.num > 0);
    I *p = out.mutable_data(j);
    p[0] = r.lo;
    p[1] = r.hi;
    p[2] = r.num;
    p[3] = r.den;
  }
  return py::make_tuple(out, stats.calls, stats.depth, stats.terminal,
                        stats.splits, stats.cells, stats.events, stats.visits,
                        stats.erased, stats.tests, stats.limit);
}
} // namespace
PYBIND11_MODULE(_bind, m) {
  m.def("build", &build, py::arg("coords").noconvert(),
        py::arg("weights").noconvert(), py::arg("quadratic") = false);
}
