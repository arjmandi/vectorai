// Worst possible challenge to a nested Dice ballot, before unseen replies are
// purchased. This code sees only weights, allowed edges and explicitly observed
// occupancy sets.
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <numeric>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace py = pybind11;
namespace {
using Tick = std::int64_t;
using Wide = __int128_t;
using Items = std::vector<int>;
using Scores = std::vector<Tick>;
using Choice = std::array<int, 3>;
using Scores3 = std::array<Scores, 3>;
using Relation = std::vector<std::vector<bool>>;
constexpr int CAP = 16;
constexpr int SOURCES = 220;
constexpr Tick UNIT = 144403552893600LL; // lcm(1,...,32)

void need(bool x) {
  if (!x)
    throw std::invalid_argument("Invalid partial ballot");
}
Tick one(int n) { return n ? (2 * UNIT) / n : 0; }
Tick overlap(int a, int b, int c) { return one(a + b) * c; }

int common(const Items &a, const Items &b) {
  int c = 0;
  auto j = b.begin();
  for (int x : a) {
    while (j != b.end() && *j < x)
      ++j;
    if (j == b.end())
      break;
    c += *j == x;
  }
  return c;
}

struct Gains {
  Tick value[CAP + 1][CAP + 1][CAP + 1]{};
  explicit Gains(int cap) {
    need(cap > 0 && cap <= CAP);
    for (int a = 0; a <= cap; ++a)
      for (int b = 0; b <= cap; ++b)
        for (int c = 0; c <= std::min(a, b); ++c)
          for (int l = 1; l <= cap; ++l) {
            int just = std::min(l, a - c), both = std::min(l - just, c);
            Tick v = one(a + l) * just +
                     std::max<Tick>(0, one(a + l) - one(b + l)) * both;
            value[a][b][c] = std::max(value[a][b][c], v);
          }
  }
};
struct Level {
  int n = 0, total = 0, left = 0, positive = 0;
  Items weight;
  std::vector<bool> known;
  std::vector<Items> set;
  Scores score;

  explicit Level(Items w)
      : n(int(w.size())), weight(w), known(n), set(n), score(n) {
    need(n > 0 && n <= SOURCES);
    for (int t : weight) {
      need(0 < t && t <= SOURCES);
      total += t;
    }
    need(total <= SOURCES);
    left = total;
  }

  void observe(int j, Items a, int cap) {
    need(0 <= j && j < n && !known[j] && a.size() <= std::size_t(cap));
    std::sort(a.begin(), a.end());
    need((a.empty() || a.front() >= 0) &&
         std::adjacent_find(a.begin(), a.end()) == a.end());
    set[j] = a;
    left -= weight[j];
    if (!a.empty()) {
      positive += weight[j];
      score[j] = UNIT * weight[j];
      for (int k = 0; k < n; ++k)
        if (known[k] && !set[k].empty()) {
          Tick v =
              overlap(int(a.size()), int(set[k].size()), common(a, set[k]));
          score[j] += v * weight[k];
          score[k] += v * weight[j];
        }
    }
    known[j] = true;
  }

  Scores worst(int q, bool precise, const Gains &g, int cap) const {
    need(0 <= q && q < n && known[q]);
    const Items &home = set[q];
    int b = int(home.size());
    Scores upper(n);
    for (int k = 0; k < n; ++k) {
      if (known[k]) {
        int a = int(set[k].size()), c = common(set[k], home);
        Tick d = precise ? g.value[a][b][c] : ((a == b && b == c) ? 0 : UNIT);
        upper[k] = score[k] - score[q] + d * left;
      } else {
        upper[k] = UNIT * (positive + left) - score[q];
      }
    }
    if (!left || !precise)
      return upper;

    // For fixed challenger length, sort the gains of atoms in and out of the
    // incumbent separately. New atoms of gain zero are available without limit.
    std::map<int, std::array<Tick, CAP + 1>> counts;
    for (int j = 0; j < n; ++j)
      if (known[j])
        for (int token : set[j]) {
          counts[token][set[j].size()] += weight[j];
        }
    std::map<int, Tick> unread;
    for (int j = 0; j < n; ++j)
      if (!known[j])
        unread[weight[j]] = -UNIT * total;
    for (int a = 1; a <= cap; ++a) {
      Scores hit, other;
      for (const auto &item : counts) {
        Tick v = 0;
        for (int r = 1; r <= cap; ++r)
          v += item.second[r] * one(a + r);
        auto &dst = std::binary_search(home.begin(), home.end(), item.first)
                        ? hit
                        : other;
        dst.push_back(v);
      }
      need(int(hit.size()) == b);
      auto prefix = [](Scores &x, int m) {
        if (int(x.size()) > m) {
          std::partial_sort(x.begin(), x.begin() + m, x.end(),
                            std::greater<Tick>());
        } else
          std::sort(x.begin(), x.end(), std::greater<Tick>());
        x.resize(m, 0);
        x.insert(x.begin(), 0);
        std::partial_sum(x.begin(), x.end(), x.begin());
      };
      prefix(hit, std::min(b, a));
      prefix(other, a);
      for (int c = 0; c <= std::min(a, b); ++c) {
        Tick base = hit[c] + other[a - c] - score[q];
        Tick self = UNIT - overlap(a, b, c);
        Tick rest = g.value[a][b][c];
        for (auto &row : unread) {
          int w = row.first;
          row.second =
              std::max(row.second, base + w * self + (left - w) * rest);
        }
      }
    }
    for (int k = 0; k < n; ++k)
      if (!known[k]) {
        Tick u = unread.at(weight[k]);
        need(u <= upper[k] && u >= UNIT * left - score[q]);
        upper[k] = u;
      }
    return upper;
  }
};

struct Path {
  bool valid = false;
  Choice pick{{-1, -1, -1}};
  Wide value = 0;
};
struct Ballot {
  int cap;
  Gains gains;
  std::array<Level, 3> level;
  std::vector<Items> before, after;
  Choice factors;

  Ballot(std::array<Items, 3> w, Relation e, Relation f, int limit)
      : cap(limit), gains(limit),
        level{{Level(w[0]), Level(w[1]), Level(w[2])}} {
    int a = level[0].n, b = level[1].n, c = level[2].n;
    need(int(e.size()) == a && int(f.size()) == b);
    before.resize(b);
    after.resize(b);
    for (int i = 0; i < a; ++i) {
      need(int(e[i].size()) == b);
      for (int j = 0; j < b; ++j)
        if (e[i][j])
          before[j].push_back(i);
    }
    bool ok = false;
    for (int j = 0; j < b; ++j) {
      need(int(f[j].size()) == c);
      for (int k = 0; k < c; ++k)
        if (f[j][k])
          after[j].push_back(k);
      if (!before[j].empty() && !after[j].empty())
        ok = true;
    }
    need(ok);
    for (int h = 0; h < 3; ++h)
      factors[h] = level[(h + 1) % 3].total * level[(h + 2) % 3].total;
  }
  void observe(int h, int j, Items a) {
    need(0 <= h && h < 3);
    level[h].observe(j, a, cap);
  }
  static int best(const Items &options, const Scores &z) {
    int i = options.front();
    for (int j : options)
      if (z[j] > z[i])
        i = j;
    return i;
  }

  Path choose(const Scores3 &u) const {
    Path p;
    for (int j = 0; j < level[1].n; ++j) {
      if (before[j].empty() || after[j].empty())
        continue;
      int i = best(before[j], u[0]), k = best(after[j], u[2]);
      // Each level fits into 64 bits. Use wider products ONLY across widths.
      Wide v = Wide(u[0][i]) * factors[0] + Wide(u[1][j]) * factors[1] +
               Wide(u[2][k]) * factors[2];
      if (!p.valid || v > p.value ||
          (v == p.value &&
           std::tie(k, j, i) < std::tie(p.pick[2], p.pick[1], p.pick[0]))) {
        p.valid = true;
        p.value = v;
        p.pick = {{i, j, k}};
      }
    }
    need(p.valid);
    return p;
  }
  std::pair<Scores, Scores> bounds(int h, int q, bool exact) const {
    need(0 <= h && h < 3);
    return {level[h].score, level[h].worst(q, exact, gains, cap)};
  }

  py::tuple status(bool precise) const {
    Scores3 s{{level[0].score, level[1].score, level[2].score}};
    Path p = choose(s);
    Choice due{}, missing{};
    bool acquired = true;
    for (int h = 0; h < 3; ++h) {
      due[h] = !level[h].known[p.pick[h]];
      missing[h] = level[h].left;
      if (due[h])
        acquired = false;
    }
    Path challenger = p;
    std::array<Tick, 3> gaps{};
    if (acquired) {
      for (int h = 0; h < 3; ++h)
        s[h] = level[h].worst(p.pick[h], precise, gains, cap);
      challenger = choose(s);
      need(challenger.value >= 0);
      for (int h = 0; h < 3; ++h)
        gaps[h] = s[h][challenger.pick[h]];
    }
    bool stop = acquired && challenger.pick == p.pick;
    return py::make_tuple(stop, p.pick, due, challenger.pick, gaps, missing);
  }
};
} // namespace

PYBIND11_MODULE(_verbena, m) {
  m.attr("unit") = UNIT;
  py::class_<Ballot>(m, "Ballot")
      .def(py::init<std::array<Items, 3>, Relation, Relation, int>())
      .def("observe", &Ballot::observe)
      .def("status", &Ballot::status)
      .def("bounds", &Ballot::bounds);
}
