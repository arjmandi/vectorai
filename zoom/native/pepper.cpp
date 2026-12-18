// An event can be a set of separated locations. Coverage means *all* its
// positions, without spending money on intervening text unless forced to.
#include "fennel.cpp"
#include <array>
#include <map>
#include <numeric>

namespace {

using Path = std::array<Pieces, 3>;
using Budgets = std::array<int, 3>;
using Tally = std::array<long long, 7>;

void append(Pieces &z, Piece p) {
  if (!z.empty() && p.first <= z.back().second)
    z.back().second = std::max(z.back().second, p.second);
  else
    z.push_back(p);
}

Pieces merge(const Pieces &a, const Pieces &b) {
  Pieces r;
  r.reserve(a.size() + b.size());
  size_t i = 0, j = 0;
  while (i < a.size() || j < b.size()) {
    if (j >= b.size() || (i < a.size() && a[i] < b[j]))
      append(r, a[i++]);
    else
      append(r, b[j++]);
  }
  return r;
}

bool includes(const Pieces &display, const Pieces &parts) {
  size_t i = 0;
  for (auto [a, b] : parts) {
    while (i < display.size() && display[i].second <= a)
      ++i;
    if (i == display.size() || display[i].first > a || display[i].second < b)
      return false;
  }
  return true;
}

int length(const Pieces &x) {
  int r = 0;
  for (auto p : x)
    r += p.second - p.first;
  return r;
}

int gap(const Pieces &z, int i) { return z[i + 1].first - z[i].second; }

// The locally cheapest completion leaves the two largest gaps open.
std::pair<int, int> largest(const Pieces &z) {
  int a = -1, b = -1;
  for (int i = 0; i + 1 < int(z.size()); ++i) {
    if (a < 0 || gap(z, i) > gap(z, a)) {
      b = a;
      a = i;
    } else if (b < 0 || gap(z, i) > gap(z, b))
      b = i;
  }
  return {a, b};
}

int enclosing(const Pieces &z) {
  return z.empty() ? 0 : z.back().second - z.front().first;
}

int lower(const Pieces &z) {
  if (z.size() <= 3)
    return length(z);
  auto [a, b] = largest(z);
  return enclosing(z) - gap(z, a) - gap(z, b);
}

// If a gap would not fit even paired with the largest other gap, it must be
// filled by every feasible extension. Collapse these gaps without a guess.
void force(Pieces &z, int width) {
  if (z.size() <= 3)
    return;
  auto [a, b] = largest(z);
  int target = enclosing(z) - width;
  Pieces t{z.front()};
  for (int i = 0; i + 1 < int(z.size()); ++i) {
    if (gap(z, i) + gap(z, i == a ? b : a) < target)
      t.back().second = z[i + 1].second;
    else
      t.push_back(z[i + 1]);
  }
  z.swap(t);
}

Pieces cover(const Pieces &z, int i, int j) {
  if (i > j)
    std::swap(i, j);
  return {{z.front().first, z[i].second},
          {z[i + 1].first, z[j].second},
          {z[j + 1].first, z.back().second}};
}

struct Build {
  Page page;
  Budgets budget;
  explicit Build(Seq valid, Budgets widths)
      : page(std::move(valid)), budget(widths) {
    need(budget.front() > 0 && budget.back() <= 224 &&
         std::is_sorted(budget.begin(), budget.end()));
  }

  void validate(const Pieces &z) const {
    int prior = -1;
    for (auto [a, b] : z) {
      need(prior < a && a < b &&
           std::binary_search(page.valid.begin(), page.valid.end(), a) &&
           std::binary_search(page.valid.begin(), page.valid.end(), b));
      prior = b;
    }
  }

  bool extend(const Path &must, Path &z, int d, Tally &t) const {
    if (d == 3)
      return true;
    ++t[4];
    const Pieces bounds = d == 0 ? must[0] : merge(must[d], z[d - 1]);
    if (bounds.size() <= 3) {
      if (length(bounds) > budget[d])
        return false;
      z[d] = bounds;
      return extend(must, z, d + 1, t);
    }
    auto [a, b] = largest(bounds);
    const int excess = enclosing(bounds) - budget[d];
    if (gap(bounds, a) + gap(bounds, b) < excess)
      return false;
    z[d] = cover(bounds, a, b);
    if (extend(must, z, d + 1, t))
      return true;
    // A more expensive prefix can admit a cheaper continuation.
    for (int i = 0; i < int(bounds.size()) - 2; ++i) {
      for (int j = i + 1; j < int(bounds.size()) - 1; ++j) {
        if ((i == a && j == b) || (i == b && j == a))
          continue;
        if (gap(bounds, i) + gap(bounds, j) < excess)
          continue;
        ++t[5];
        z[d] = cover(bounds, i, j);
        if (extend(must, z, d + 1, t))
          return true;
      }
    }
    return false;
  }

  Pieces nearest(const Pieces &room, int width, int where) const {
    const auto &s = page.valid;
    int distance = 1000000000;
    Pieces z;
    for (auto [a, b] : room) {
      int lo = index(s, a), hi = index(s, b);
      int i = std::max(lo, std::min(hi - 1, index(s, where + 1) - 1));
      for (int sign : {-1, 1}) {
        for (int j = i + (sign > 0); j >= lo && j < hi; j += sign) {
          if (s[j + 1] - s[j] > width)
            continue;
          int d = std::max({0, where + 1 - s[j + 1], s[j] - where});
          if (d < distance) {
            distance = d;
            z = {{s[j], s[j + 1]}};
          }
          break;
        }
      }
    }
    return z;
  }

  auto ordered(Path fixed, const std::vector<Pieces> &events,
               const Seq &priority, int center, bool pad = false) const {
    Tally t{};
    Path z;
    for (int j = 0; j < 3; ++j) {
      validate(fixed[j]);
      if (j)
        fixed[j] = merge(fixed[j], fixed[j - 1]);
    }
    for (const auto &h : events) {
      validate(h);
      need(!h.empty());
    }
    need(extend(fixed, z, 0, t));
    // A per-event bit records the final decision on the requested level.
    Seq agreed;
    for (int key : priority) {
      need(key >= 0 && key / 3 < int(events.size()));
      int level = key % 3;
      const auto &h = events[key / 3];
      ++t[0];
      if (includes(fixed[level], h)) {
        ++t[1];
        agreed.push_back(1);
        continue;
      }
      bool hit = includes(z[level], h);
      auto first = merge(fixed[level], h);
      if (!hit && lower(first) > budget[level]) {
        ++t[2];
        agreed.push_back(0);
        continue;
      }
      Path next = fixed;
      next[level].swap(first);
      bool ok = true;
      for (int j = level; j < 3; ++j) {
        if (j > level)
          next[j] = merge(next[j], next[j - 1]);
        if (!hit && lower(next[j]) > budget[j]) {
          ok = false;
          break;
        }
        force(next[j], budget[j]);
      }
      if (ok && !hit) {
        Path proposed;
        ok = extend(next, proposed, 0, t);
        if (ok)
          z.swap(proposed);
      }
      if (ok) {
        ++t[3];
        fixed.swap(next);
      } else
        ++t[6];
      agreed.push_back(ok ? 1 : 0);
    }
    if (pad) {
      Pieces room{{0, page.valid.back()}};
      for (int j = 2; j >= 0; --j) {
        if (z[j].empty())
          z[j] = nearest(room, budget[j], center);
        z[j] = page.fill(z[j], room, budget[j]);
        room = z[j];
      }
    }
    for (int j = 0; j < 3; ++j) {
      validate(z[j]);
      need(z[j].size() <= 3 && length(z[j]) <= budget[j] &&
           includes(z[j], fixed[j]));
      if (j)
        need(includes(z[j], z[j - 1]));
    }
    for (size_t j = 0; j < priority.size(); ++j)
      need(includes(z[priority[j] % 3], events[priority[j] / 3]) ==
           bool(agreed[j]));
    return std::make_tuple(z, agreed, t);
  }

  // Merge multi-run events with equally protected contiguous events. A cap
  // limits how many events can be considered, never the number of placements.
  auto menu(const Path &fixed, const std::vector<Pieces> &raw,
            const Scores &weight, int cap, int center,
            const Seq &families) const {
    need(weight.size() == raw.size() && cap > 0);
    std::map<Pieces, double> pool;
    for (size_t i = 0; i < raw.size(); ++i) {
      validate(raw[i]);
      need(!raw[i].empty() && std::isfinite(weight[i]) && weight[i] >= 0);
      if (weight[i] > 0 && lower(raw[i]) <= budget.back())
        pool[raw[i]] += weight[i];
    }
    std::vector<Pieces> events;
    Scores mass;
    for (auto &k : pool) {
      events.push_back(k.first);
      mass.push_back(k.second);
    }
    Seq ids(events.size());
    std::iota(ids.begin(), ids.end(), 0);
    std::sort(ids.begin(), ids.end(), [&](int a, int b) {
      return mass[a] > mass[b] || (mass[a] == mass[b] && a < b);
    });
    if (int(ids.size()) > cap)
      ids.resize(cap);
    std::vector<Path> paths;
    std::vector<Tally> stats;
    Scores sums;
    for (int family : families) {
      need(0 <= family && family < 6);
      const int order = family % 3;
      std::vector<std::tuple<int, double, double, int, int>> seq;
      for (int i : ids) {
        double rank =
            mass[i] / (family >= 3 ? std::sqrt(double(length(events[i]))) : 1.);
        for (int j = 0; j < 3; ++j) {
          double v = order == 1 ? rank * (3 - j) : rank;
          seq.emplace_back(order == 2 ? j : 0, -v, -rank, i, j);
        }
      }
      std::sort(seq.begin(), seq.end());
      Seq priority;
      for (auto item : seq)
        priority.push_back(std::get<3>(item) * 3 + std::get<4>(item));
      auto [runs, agree, t] = ordered(fixed, events, priority, center, true);
      paths.push_back(runs);
      stats.push_back(t);
      for (auto &z : runs) {
        double sum = 0;
        for (int i : ids)
          if (includes(z, events[i]))
            sum += mass[i];
        sums.push_back(sum);
      }
    }
    return std::make_tuple(paths, stats, sums);
  }
};
} // namespace
PYBIND11_MODULE(_pepper, m) {
  py::class_<Build>(m, "Build")
      .def(py::init<Seq, Budgets>())
      .def("ordered", &Build::ordered)
      .def("menu", &Build::menu);
}
