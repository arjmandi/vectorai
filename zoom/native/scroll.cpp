// Exact dynamic programming over start positions as either dense or run-length
// signals. No Python callbacks during the sliding maxima or reconstruction.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <utility>
#include <vector>

namespace scroll {
namespace py = pybind11;
using std::invalid_argument;
using std::vector;
using Money = std::int64_t;
using Points = py::array_t<int, py::array::c_style>;
using Weights = py::array_t<Money, py::array::c_style>;
constexpr int max_n = 100000000;

struct Change {
  int x;
  Money y;
};
using Runs = vector<Change>;

void push(Runs &a, int x, Money y) {
  if (a.empty() || a.back().y != y)
    a.push_back({x, y});
}

void limits(int n, const Points &width) {
  if (width.ndim() != 1 || !width.size() || width.size() > 256 || n < 1 ||
      n > max_n)
    throw invalid_argument("Number or extent of windows");
  int last = 0;
  for (int k = 0; k < width.size(); ++k) {
    int w = width.data()[k];
    if (w <= last || w > n)
      throw invalid_argument("Increasing positive allowances only");
    last = w;
  }
}

void bound(Money &remaining, Money v) {
  if (v > remaining || v < -remaining)
    throw invalid_argument("Unsafe total score");
  remaining -= v < 0 ? -v : v;
}

// Dilation of a run with starts in [a,b) contributes on [a-d,b).
// The index of a maximizing run is nondecreasing. All dead runs are retired
// once.
Runs slide(const Runs &x, int d, int n) {
  vector<int> queue(x.size());
  int lo = 0, hi = 0, q = 0, m = (int)x.size(), i = 0;
  Runs out;
  while (i < n) {
    while (q < m && x[q].x <= i + d) {
      while (hi > lo && x[queue[hi - 1]].y < x[q].y)
        --hi;
      queue[hi++] = q++;
    }
    while (lo < hi && queue[lo] + 1 < m && x[queue[lo] + 1].x <= i)
      ++lo;
    if (lo == hi)
      throw std::logic_error("Lost a preceding display");
    int lead = queue[lo];
    push(out, i, x[lead].y);
    int next = lead + 1 < m ? x[lead + 1].x : n;
    if (q < m)
      next = std::min(next, x[q].x - d);
    i = next;
  }
  if (out.size() > x.size())
    throw std::logic_error("Too many dilated jumps");
  return out;
}

Runs sum(const Runs &x, const Runs &y) {
  Runs out;
  int a = 0, b = 0, A = (int)x.size(), B = (int)y.size();
  Money v = 0, w = 0;
  while (a < A || b < B) {
    int i = a < A ? x[a].x : max_n + 2;
    int j = b < B ? y[b].x : max_n + 2;
    if (i <= j)
      v = x[a++].y;
    if (j <= i)
      w = y[b++].y;
    push(out, std::min(i, j), v + w);
  }
  return out;
}

int best(const Runs &x, int start, int stop) {
  int at = -1;
  Money max = std::numeric_limits<Money>::min();
  for (int k = 0; k < (int)x.size() && x[k].x <= stop; ++k) {
    if (k + 1 < (int)x.size() && x[k + 1].x <= start)
      continue;
    if (x[k].y > max) {
      max = x[k].y;
      at = std::max(start, x[k].x);
    }
  }
  if (at < 0)
    throw std::logic_error("Missing best start");
  return at;
}

Money value(const Runs &x, int point) {
  auto it = std::upper_bound(x.begin(), x.end(), point,
                             [](int p, const Change &q) { return p < q.x; });
  return (it - 1)->y;
}

using Row = vector<Money>;
Row dense(const Row &last, const Runs &input, int d, int n) {
  Row out(n);
  int k = 0, m = (int)input.size();
  if (last.empty()) {
    for (int q = 0; q < n; ++q) {
      if (k + 1 < m && input[k + 1].x == q)
        ++k;
      out[q] = input[k].y;
    }
    return out;
  }
  vector<int> queue(last.size());
  int lo = 0, hi = 0, next = 0;
  for (int q = 0; q < n; ++q) {
    if (k + 1 < m && input[k + 1].x == q)
      ++k;
    while (next <= q + d) {
      while (hi > lo && last[queue[hi - 1]] < last[next])
        --hi;
      queue[hi++] = next++;
    }
    while (queue[lo] < q)
      ++lo;
    out[q] = input[k].y + last[queue[lo]];
  }
  return out;
}

py::dict solve(int n, const Points &width, const vector<Runs> &inputs,
               bool full) {
  int k = (int)inputs.size();
  vector<int> pos(k), free(k), states(k), events(k);
  vector<Money> pay(k), independent(k);
  const int *c = width.data();
  vector<Runs> table;
  vector<Row> all;
  Money memory = 0, optimum = 0;
  if (full && (Money)k * n > 35000000)
    throw invalid_argument("Dense table exceeds verification limit");
  for (int j = 0; j < k; ++j) {
    const auto &v = inputs[j];
    int end = n - c[j] + 1;
    int step = j ? c[j] - c[j - 1] : 0;
    free[j] = best(v, 0, end - 1);
    independent[j] = value(v, free[j]);
    events[j] = (int)v.size();
    if (full) {
      if (j == 0)
        all.push_back(dense({}, v, 0, end));
      else
        all.push_back(dense(all.back(), v, step, end));
      states[j] = (int)all.back().size();
      memory += sizeof(Money) * all.back().capacity();
    } else {
      if (j == 0)
        table.push_back(v);
      else
        table.push_back(sum(v, slide(table.back(), step, end)));
      states[j] = (int)table.back().size();
      memory += sizeof(Change) * table.back().capacity();
    }
  }
  int lo = 0, hi = n - c[k - 1];
  Money trace = 0;
  for (int j = k - 1; j >= 0; --j) {
    if (full)
      pos[j] =
          (int)(std::max_element(all[j].begin() + lo, all[j].begin() + hi + 1) -
                all[j].begin());
    else
      pos[j] = best(table[j], lo, hi);
    pay[j] = value(inputs[j], pos[j]);
    if (j == k - 1)
      optimum = full ? all[j][pos[j]] : value(table[j], pos[j]);
    trace += pay[j];
    if (j) {
      lo = pos[j];
      hi = lo + c[j] - c[j - 1];
    }
  }
  if (optimum != trace)
    throw std::logic_error("Broken sparse witness");
  py::dict ans;
  ans["start"] = pos;
  ans["credit"] = pay;
  ans["free"] = free;
  ans["best"] = independent;
  ans["optimum"] = optimum;
  ans["states"] = states;
  ans["events"] = events;
  ans["table_bytes"] = memory;
  return ans;
}

py::dict observations(int n, const Points &width, const Points &spans,
                      const Weights &reward, bool full) {
  limits(n, width);
  int k = (int)width.size(), m = spans.ndim() == 2 ? (int)spans.shape(0) : 0;
  if (spans.ndim() != 2 || spans.shape(1) != 2 || reward.ndim() != 1 ||
      reward.size() != m || m > max_n)
    throw invalid_argument("Check observation arrays");
  auto x = spans.unchecked<2>();
  auto u = reward.unchecked<1>();
  Money room = std::numeric_limits<Money>::max() / k;
  for (int j = 0; j < m; ++j) {
    if (x(j, 0) < 0 || x(j, 0) >= x(j, 1) || x(j, 1) > n ||
        (j && (x(j, 0) < x(j - 1, 0) || x(j, 1) < x(j - 1, 1))))
      throw invalid_argument("Observations must be ordered in both endpoints");
    bound(room, u(j));
  }
  vector<Runs> columns(k);
  for (int j = 0; j < k; ++j) {
    const int w = width.data()[j], end = n - w + 1;
    auto &level = columns[j];
    auto advance = [&](int &q) {
      while (q < m && (x(q, 1) - x(q, 0) > w || !u(q)))
        ++q;
    };
    int a = 0, b = 0, i = 0;
    Money current = 0;
    advance(a);
    advance(b);
    while (i < end) {
      while (a < m && x(a, 1) - w <= i) {
        current += u(a);
        ++a;
        advance(a);
      }
      while (b < m && x(b, 0) < i) {
        current -= u(b);
        ++b;
        advance(b);
      }
      push(level, i, current);
      int next = a == m ? end : x(a, 1) - w;
      if (b < m)
        next = std::min(next, x(b, 0) + 1);
      i = next;
    }
  }
  return solve(n, width, columns, full);
}

py::dict general(int n, const Points &width, const vector<Weights> &jumps,
                 bool full) {
  limits(n, width);
  if (jumps.size() != static_cast<std::size_t>(width.size()))
    throw invalid_argument("One signal per allowance");
  Money room = std::numeric_limits<Money>::max();
  vector<Runs> columns(jumps.size());
  for (int j = 0; j < (int)jumps.size(); ++j) {
    const auto &items = jumps[j];
    if (items.ndim() != 2 || items.shape(1) != 2 || items.shape(0) > max_n)
      throw invalid_argument("Check signal");
    int last = -1, end = n - width.data()[j] + 1;
    auto col = items.unchecked<2>();
    auto &v = columns[j];
    Money running = 0;
    int count = (int)items.shape(0);
    for (int q = 0; q < count;) {
      Money t = col(q, 0);
      if (t <= last || t < 0 || t >= end)
        throw invalid_argument("Unsorted shifts");
      if (last == -1 && t > 0)
        push(v, 0, 0);
      last = (int)t;
      do {
        bound(room, col(q, 1));
        running += col(q++, 1);
      } while (q < count && col(q, 0) == t);
      push(v, last, running);
    }
    if (v.empty())
      push(v, 0, 0);
  }
  return solve(n, width, columns, full);
}
} // namespace scroll

PYBIND11_MODULE(_scroll, m) {
  m.def("observations", &scroll::observations);
  m.def("general", &scroll::general);
}
