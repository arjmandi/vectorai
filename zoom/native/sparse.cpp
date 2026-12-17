// Distinct query words emit a signal within their own passage. Coordinates
// are zero based. Cores are contiguous, partition the book and never straddle
// passage ends. The smooth law and the flat window have different events.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template <class T> using Buf = py::array_t<T, py::array::c_style>;
using D = Buf<double>;
using I = Buf<int>;
using L = Buf<int64_t>;
constexpr int scales[3] = {12, 40, 120};

void require(bool v) {
  if (!v)
    throw std::invalid_argument(
        "Check core ends, passage ends, term addresses and weights");
}

struct Term {
  int first, past, current;
  double weight, log_weight;
};

// A run [x,y) has one value. For a strict maximum start a new plateau.
// Extend an existing plateau only when adjacent. A tie across a gap loses.
struct Peak {
  double best = -1;
  int start = 0, stop = 0;
  void consider(double val, int x, int y) {
    if (val > best) {
      best = val;
      start = x;
      stop = y;
    } else if (val == best && x == stop)
      stop = y;
  }
  int middle() const { return start + (stop - start - 1) / 2; }
};

py::tuple peaks(const I &cores, const I &ends, const I &ptr, const I &loc,
                const D &weights, bool smooth, bool flat, bool dense) {
  require(cores.ndim() == 1 && ends.ndim() == 1 && ptr.ndim() == 1 &&
          loc.ndim() == 1 && weights.ndim() == 1);
  require(cores.size() > 0 && cores.size() <= 10000000 && ends.size() > 0 &&
          ends.size() <= cores.size());
  require(weights.size() <= 100000 && ptr.size() == weights.size() + 1 &&
          loc.size() <= 100000000);
  require(smooth || flat);
  const int *R = cores.data(), *E = ends.data(), *P = ptr.data(),
            *X = loc.data();
  int k = int(weights.size()), n = int(cores.size()), pages = int(ends.size());
  require(P[0] == 0 && P[k] == loc.size() && E[pages - 1] == R[n - 1] &&
          R[n - 1] <= 100000000);
  for (int j = 0; j < n; j++)
    require(R[j] > (j ? R[j - 1] : 0));
  for (int j = 0, u = 0; j < pages; j++) {
    require(E[j] > (j ? E[j - 1] : 0));
    while (u < n && R[u] < E[j])
      ++u;
    require(u < n && R[u] == E[j]);
  }
  std::vector<int> cursors;
  for (int j = 0; j < k; j++) {
    require(P[j] >= 0 && P[j + 1] > P[j] && P[j + 1] <= loc.size());
    require(std::isfinite(weights.data()[j]) && weights.data()[j] > 0 &&
            weights.data()[j] < 1e20);
    for (int s = P[j]; s < P[j + 1]; s++)
      require(X[s] >= 0 && X[s] < R[n - 1] && (s == P[j] || X[s] > X[s - 1]));
    cursors.push_back(P[j]);
  }
  int width = (smooth ? 3 : 0) + (flat ? 3 : 0);
  D values({width, n});
  I where({width, n});
  L counts(4);
  auto q = counts.mutable_data();
  std::fill(q, q + 4, 0);
  std::vector<Term> active;
  std::vector<int> events;
  int cell = 0;
  for (int page = 0; page < pages; page++) {
    int begin = page ? E[page - 1] : 0, end = E[page];
    active.clear();
    for (int j = 0; j < k; j++) {
      int first = cursors[j];
      while (cursors[j] < P[j + 1] && X[cursors[j]] < end)
        ++cursors[j];
      if (cursors[j] == first)
        continue;
      const double a = weights.data()[j];
      active.push_back({first, cursors[j], first, a, std::log1p(a)});
    }
    int first_cell = cell;
    while (cell < n && R[cell] <= end)
      ++cell;

    // The true maximum lies at a core endpoint or a post. The dense
    // reference also visits every intermediate word, in the same order.
    if (smooth) {
      for (int c = first_cell; c < cell; ++c) {
        int left = c ? R[c - 1] : 0, last = R[c] - 1;
        Peak best[3];
        for (int x = left;;) {
          double val[3] = {};
          int next = last;
          for (auto &t : active) {
            while (t.current < t.past && X[t.current] <= x)
              ++t.current;
            int d = t.current > t.first ? x - X[t.current - 1] : end - begin;
            if (t.current < t.past) {
              d = std::min(d, X[t.current] - x);
              next = std::min(next, X[t.current]);
            }
            for (int s = 0; s < 3; s++) {
              double ratio = double(scales[s]) / (scales[s] + d);
              val[s] += std::log1p(t.weight * (ratio * ratio));
            }
          }
          ++q[0];
          for (int s = 0; s < 3; s++)
            best[s].consider(val[s], x, x + 1);
          if (x == last)
            break;
          x = dense ? x + 1 : next;
        }
        for (int s = 0; s < 3; s++) {
          values.mutable_data(s)[c] = best[s].best;
          where.mutable_data(s)[c] =
              active.empty() ? left + (last - left) / 2 : best[s].start;
        }
      }
    }

    if (!flat)
      continue;
    for (int s = 0; s < 3; s++) {
      int h = scales[s], row = (smooth ? 3 : 0) + s;
      events.clear();
      for (auto &t : active) {
        t.current = t.first;
        if (!dense) {
          for (int u = t.first; u < t.past; u++) {
            int low = X[u] - h, high = X[u] + h + 1;
            if (low > begin)
              events.push_back(low);
            if (high < end)
              events.push_back(high);
          }
        }
      }
      if (!dense) {
        std::sort(events.begin(), events.end());
        events.erase(std::unique(events.begin(), events.end()), events.end());
      }
      size_t e = 0;
      for (int c = first_cell; c < cell; ++c) {
        int left = c ? R[c - 1] : 0, right = R[c];
        Peak best;
        for (int x = left; x < right;) {
          while (e < events.size() && events[e] <= x)
            ++e;
          int y =
              dense ? x + 1
                    : (e < events.size() ? std::min(right, events[e]) : right);
          double score = 0;
          for (auto &t : active) {
            while (t.current < t.past && X[t.current] < x - h)
              ++t.current;
            if (t.current < t.past && X[t.current] <= x + h)
              score += t.log_weight;
          }
          ++q[s + 1];
          best.consider(score, x, y);
          x = y;
        }
        values.mutable_data(row)[c] = best.best;
        where.mutable_data(row)[c] = best.middle();
      }
    }
  }
  require(cell == n);
  return py::make_tuple(values, where, counts);
}
} // namespace
PYBIND11_MODULE(_sparse, m) { m.def("peaks", &peaks); }
