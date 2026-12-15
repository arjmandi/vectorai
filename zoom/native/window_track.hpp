// Certified minimax loss over the entire range of possible reading lengths.
#pragma once
#include "window_events.hpp"

namespace win {
using Bands = vector<Bin>;

inline void put(Bands &x, int lo, int hi) {
  if (lo > hi)
    return;
  if (!x.empty() && lo <= x.back().hi + 1)
    x.back().hi = std::max(x.back().hi, hi);
  else
    x.push_back({lo, hi});
}
inline Bands combine(const Bands &prev, const Bands &now, int difference) {
  Bands out;
  size_t i = 0, j = 0;
  while (i < prev.size() && j < now.size()) {
    put(out, std::max(prev[i].lo - difference, now[j].lo),
        std::min(prev[i].hi, now[j].hi));
    if (prev[i].hi < now[j].hi)
      ++i;
    else
      ++j;
  }
  return out;
}

struct Effort {
  Count tested = 0, steps = 0, events = 0, runs = 0, peak = 0;
};

// For a width b, only events separated by more than b positions can
// change the score. Lists shrink monotonically within each feasibility test.
struct Ranges {
  const Flow &f;
  const vector<int> &succ;
  vector<int> birth, death;
  bool sparse;
  int previous = 0;
  Ranges(const Flow &flow, const vector<int> &successor, bool trim)
      : f(flow), succ(successor), sparse(trim) {
    if (sparse) {
      birth.reserve(f.p);
      death.reserve(f.p);
      for (int i = 0; i < f.p; ++i) {
        birth.push_back(i);
        death.push_back(i);
      }
    }
  }
  Bands reach(int width, int level, Effort &cost) {
    if (width < 1 || width > f.n || width < previous || level < 1)
      throw invalid_argument("Check width, order and target");
    previous = width;
    int n = f.n - width;
    auto starts = [&](int i) {
      return !f.prev[i] || f.end[i] - f.prev[i] > width;
    };
    auto stops = [&](int i) {
      return succ[i] > f.n || succ[i] - f.end[i] > width;
    };
    if (sparse) {
      auto fewer = [](vector<int> &list, auto use) {
        size_t k = 0;
        for (int i : list)
          if (use(i))
            list[k++] = i;
        list.resize(k);
      };
      cost.tested += birth.size() + death.size();
      fewer(birth, starts);
      fewer(death, stops);
    }
    int a = 0, b = 0;
    int nx = sparse ? int(birth.size()) : f.p;
    int ny = sparse ? int(death.size()) : f.p;
    auto plus = [&]() {
      if (!sparse)
        while (a < nx && !starts(a))
          ++a;
      return a < nx ? std::max(0, f.end[sparse ? birth[a] : a] - width) : n + 1;
    };
    auto minus = [&]() {
      if (!sparse)
        while (b < ny && !stops(b))
          ++b;
      return b < ny ? f.end[sparse ? death[b] : b] : n + 1;
    };
    Bands out;
    int total = 0, begin = -1, nowPlus = plus(), nowMinus = minus();
    while (std::min(nowPlus, nowMinus) <= n) {
      int s = std::min(nowPlus, nowMinus);
      while (nowPlus == s) {
        ++total;
        ++a;
        nowPlus = plus();
      }
      while (nowMinus == s) {
        --total;
        ++b;
        nowMinus = minus();
      }
      if (total >= level) {
        if (begin < 0)
          begin = s;
      } else if (begin >= 0) {
        put(out, begin, s - 1);
        begin = -1;
      }
    }
    if (begin >= 0)
      put(out, begin, n);
    if (!sparse)
      cost.tested += a + b;
    cost.events += a + b;
    cost.runs += out.size();
    ++cost.steps;
    return out;
  }
};

inline Ints valid(const Flow &f, int width, int required, bool sparse) {
  if (width < 0 || width > f.n || required < 0)
    throw invalid_argument("Check window dimensions");
  if (required == 0)
    return pairs({{0, f.n - width}});
  if (!width)
    return pairs({});
  auto succ = f.successor();
  Ranges sweep(f, succ, sparse);
  Effort cost;
  auto bins = sweep.reach(width, required, cost);
  vector<Link> result;
  for (auto x : bins)
    result.emplace_back(x.lo, x.hi);
  return pairs(result);
}

struct Track {
  const Flow &f;
  const vector<int> succ;
  const Ints minima;
  Effort cost;
  vector<Link> witness;
  int obstruction = -1;
  explicit Track(const Flow &flow)
      : f(flow), succ(f.successor()), minima(f.minima()) {}
  bool probe(int d, bool sparse) {
    const int *w = minima.data();
    Ranges ranges(f, succ, sparse);
    vector<Bands> trace;
    Count size = 0;
    for (int i = d; i < f.paths; ++i) {
      auto feasible = ranges.reach(w[3 * i], i + 1 - d, cost);
      if (i > d && !feasible.empty())
        feasible = combine(trace.back(), feasible, w[3 * i] - w[3 * i - 3]);
      if (feasible.empty()) {
        obstruction = i + 1;
        return false;
      }
      size += feasible.size();
      cost.peak = std::max(cost.peak, size);
      trace.push_back(std::move(feasible));
    }
    vector<Link> backward;
    backward.emplace_back(f.n, 0);
    int start = 0, width = f.n;
    for (int i = f.paths - 1; i >= d; --i) {
      const auto &row = trace[i - d];
      int now = w[3 * i];
      bool ok = false;
      for (auto band : row) {
        int s = std::max(start, band.lo);
        if (s <= band.hi && s + now <= start + width) {
          start = s;
          width = now;
          if (now != f.n)
            backward.emplace_back(now, s);
          ok = true;
          break;
        }
      }
      if (!ok)
        throw std::logic_error("No reachable predecessor");
    }
    if (f.n > 0)
      backward.emplace_back(0, start);
    witness.assign(backward.rbegin(), backward.rend());
    return true;
  }

  py::dict solve(bool sparse) {
    vector<Link> attempts;
    int bad = -1, good = f.paths;
    auto try_d = [&](int d) {
      bool yes = probe(d, sparse);
      attempts.emplace_back(d, yes ? 0 : obstruction);
      if (yes)
        good = d;
      else
        bad = d;
      return yes;
    };
    if (!try_d(0)) {
      // Small errors are common on short queries. Bracket by doubling
      // before binary search. A gap of K always admits an empty promise.
      for (int test = 1;; test *= 2)
        if (try_d(std::min(test, f.paths)))
          break;
      while (bad + 1 < good)
        try_d((bad + good) / 2);
    }
    py::dict result;
    result["minimum"] = minima;
    result["regret"] = good;
    result["trace"] = pairs(witness);
    result["probes"] = pairs(attempts);
    result["stages"] = cost.steps;
    result["filtered"] = cost.tested;
    result["changes"] = cost.events;
    result["runs"] = cost.runs;
    result["max_history"] = cost.peak;
    return result;
  }
};
} // namespace win
