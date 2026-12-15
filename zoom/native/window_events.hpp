// A threshold implementation of the semi-local LCS recurrence (Tiskin).
// Entries use one-based end addresses. All public windows are half-open [a,b).
#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace win {
namespace py = pybind11;
using std::invalid_argument;
using std::pair;
using std::vector;
using Ints = py::array_t<int, py::array::c_style>;
using Link = pair<int, int>;
using Count = std::int64_t;
struct Bin {
  int lo, hi;
}; // Both ends inclusive on the start-coordinate axis.
static constexpr int limit = 100000000;

inline void checkseq(const Ints &x) {
  if (x.ndim() != 1 || x.size() > limit)
    throw invalid_argument("Expected a sequence of term IDs");
}
inline void check_queries(const Ints &p, int n) {
  if (p.ndim() != 2 || p.shape(1) != 2 || p.shape(0) > limit)
    throw invalid_argument("Expected a two-column request array");
  const int *x = p.data();
  for (int i = 0; i < p.shape(0); ++i)
    if (x[2 * i] < 0 || x[2 * i + 1] > n || x[2 * i] > x[2 * i + 1])
      throw invalid_argument("Window outside source");
}
inline Ints pairs(const vector<Link> &data) {
  Ints out({int(data.size()), 2});
  int *p = out.mutable_data();
  for (auto x : data) {
    *p++ = x.first;
    *p++ = x.second;
  }
  return out;
}
inline Ints numbers(const vector<int> &data) {
  Ints out(int(data.size()));
  std::copy(data.begin(), data.end(), out.mutable_data());
  return out;
}

struct Thresholds {
  vector<int> left;
  const int *target;
  int m;
  explicit Thresholds(const Ints &y)
      : left(y.size(), 0), target(y.data()), m(int(y.size())) {}
  int emit(int end, int term, int first = 0) {
    int t = end;
    for (int i = first; i < m; ++i) {
      int v = left[i];
      bool change = (term == target[i]) | (v > t);
      left[i] = change ? t : v;
      t = change ? v : t;
    }
    return t;
  }
};
inline Ints scan(const Ints &source, const Ints &target, bool skip) {
  checkseq(source);
  checkseq(target);
  std::unordered_map<int, int> first;
  if (skip)
    for (int i = 0; i < target.size(); ++i)
      first.emplace(target.data()[i], i);
  Thresholds state(target);
  vector<Link> result;
  for (int j = 0; j < source.size(); ++j) {
    int x = source.data()[j], t;
    if (skip) {
      auto it = first.find(x);
      if (it == first.end())
        continue;
      t = state.emit(j + 1, x, it->second);
    } else
      t = state.emit(j + 1, x);
    if (t != j + 1)
      result.emplace_back(j + 1, t);
  }
  return pairs(result);
}

struct Posts {
  std::unordered_map<int, vector<int>> by_term;
  int n;
  explicit Posts(const Ints &source) {
    checkseq(source);
    n = int(source.size());
    for (int k = 0; k < n; ++k)
      by_term[source.data()[k]].push_back(k + 1);
  }
  struct Visit {
    const vector<int> *items;
    int offset, term, first;
    int address() const { return (*items)[offset]; }
    bool operator<(const Visit &rhs) const { return address() > rhs.address(); }
  };
  Ints field(const Ints &target) const {
    checkseq(target);
    std::priority_queue<Visit> heap;
    std::unordered_map<int, int> seen;
    size_t size = 0;
    for (int j = 0; j < target.size(); ++j) {
      int w = target.data()[j];
      if (!seen.emplace(w, j).second)
        continue;
      auto p = by_term.find(w);
      if (p != by_term.end()) {
        heap.push({&p->second, 0, w, j});
        size += p->second.size();
      }
    }
    Thresholds state(target);
    Ints out({int(size), 2});
    int *data = out.mutable_data();
    while (!heap.empty()) {
      auto v = heap.top();
      heap.pop();
      auto r = v.address();
      *data++ = r;
      *data++ = state.emit(r, v.term, v.first);
      if (++v.offset < int(v.items->size()))
        heap.push(v);
    }
    return out;
  }
  Count position_bytes() const {
    Count v = 0;
    for (auto &k : by_term)
      v += k.second.capacity();
    return v * sizeof(int); // Separate from the container, keys and allocator
                            // overhead.
  }
  int vocabulary() const { return int(by_term.size()); }
};

struct Flow {
  int n, p, paths;
  vector<int> end, prev;
  Flow(int size, const Ints &links) : n(size) {
    if (n < 0 || n > limit || links.ndim() != 2 || links.shape(1) != 2 ||
        links.shape(0) > n)
      throw invalid_argument("Incompatible event array");
    p = int(links.shape(0));
    paths = 0;
    end.resize(p);
    prev.resize(p);
    // Keep only the active endpoints in the verifier. On sparse queries this
    // avoids writing an n-entry or even p-entry reverse map.
    std::unordered_map<int, bool> live;
    for (int i = 0; i < p; ++i) {
      int j = links.data()[2 * i], h = links.data()[2 * i + 1];
      if (j <= 0 || j > n || (i && j <= end[i - 1]) || h < 0 || h >= j)
        throw invalid_argument("Invalid predecessor");
      if (h == 0)
        ++paths;
      else if (live.erase(h) != 1)
        throw invalid_argument("Unknown or repeated predecessor");
      live[j] = true;
      end[i] = j;
      prev[i] = h;
    }
  }
  Count bytes() const { return 2LL * p * sizeof(int); }
  vector<int> successor() const {
    vector<int> next(p, n + 1);
    std::unordered_map<int, int> index;
    for (int i = 0; i < p; ++i) {
      if (prev[i]) {
        auto k = index.find(prev[i]);
        if (k == index.end())
          throw invalid_argument("Predecessor unavailable");
        next[k->second] = end[i];
        index.erase(k);
      }
      index.emplace(end[i], i);
    }
    return next;
  }
  static void update(vector<int> &live, int h, int pos) {
    if (h) {
      auto it = std::lower_bound(live.begin(), live.end(), h);
      if (it == live.end() || *it != h)
        throw invalid_argument("Broken path");
      live.erase(it);
    }
    live.push_back(pos);
  }
  int score(int a, int b) const {
    if (a < 0 || a > b || b > n)
      throw invalid_argument("Outside range");
    auto fr = std::upper_bound(end.begin(), end.end(), a) - end.begin();
    auto to = std::upper_bound(end.begin() + fr, end.end(), b) - end.begin();
    int s = 0;
    for (auto i = fr; i < to; ++i)
      s += prev[i] <= a;
    return s;
  }
  // Single sweep of the active set. In addition to first widths, keep one
  // leftmost shortest witness per count and the number of such ties.
  Ints minima() const {
    Ints result({paths, 3});
    int *row = result.mutable_data();
    vector<int> live;
    live.reserve(paths);
    for (int j = 0; j < p; ++j) {
      update(live, prev[j], end[j]);
      auto d = int(live.size());
      if (!prev[j])
        row[3 * d - 3] = n + 1;
      for (int i = 0; i < d; ++i) {
        int s = live[d - i - 1] - 1;
        int width = end[j] - s;
        int *f = row + 3 * i;
        if (width < f[0]) {
          f[0] = width;
          f[1] = s;
          f[2] = 1;
        } else if (width == f[0])
          ++f[2];
      }
    }
    return result;
  }
};
} // namespace win
