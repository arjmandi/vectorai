// Pay by integer capacity. Along x[r]-b constant the opening state is
// fixed for every candidate start. Closing [a,r) raises a prefix only.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using I = std::int64_t;
using Z = __int128;
using Data = py::array_t<I, py::array::c_style>;
using Bits = py::array_t<bool>;
constexpr I top = I(1) << 60;
void insist(bool ok) {
  if (!ok)
    throw std::invalid_argument("Check capacity, coordinate and weight limits");
}
struct Active {
  struct Node {
    int parent, count, first, last;
    I step;
  };
  std::vector<Node> set;
  explicit Active(int size) : set(size) {}
  int find(int k) {
    auto &v = set;
    while (v[k].parent != k) {
      v[k].parent = v[v[k].parent].parent;
      k = v[k].parent;
    }
    return k;
  }
  void erase(int k) {
    auto &v = set;
    int a = find(k), b = find(k + 1);
    insist(a != b && v[a].last == k && v[b].first == k + 1);
    if (v[a].count < v[b].count)
      std::swap(a, b);
    v[b].parent = a;
    v[a].count += v[b].count;
    v[a].first = std::min(v[a].first, v[b].first);
    v[a].last = std::max(v[a].last, v[b].last);
  }
  int last(int k) { return set[find(k)].first - 1; }
  int after(int k) { return set[find(k + 1)].last; }
};

py::tuple solve(Data cost, Data spans, Data mass, Data limits, bool direct) {
  insist(cost.ndim() == 1 && spans.ndim() == 2 && spans.shape(1) == 2 &&
         mass.ndim() == 1 && mass.size() == spans.shape(0) &&
         limits.ndim() == 1 && limits.size() > 0 && cost.size() <= 10000000 &&
         mass.size() <= 10000000 && limits.size() <= 8193);
  const int m = int(mass.size()), n = int(cost.size()), q = int(limits.size());
  auto cap = limits.unchecked<1>();
  for (int i = 0; i < q; ++i)
    insist(cap(i) >= 0 && cap(i) <= 8192 && (i == 0 || cap(i) > cap(i - 1)));
  const int B = int(cap(q - 1)), scale = B + 1;
  insist(I(n + 1) * scale <= 20000000);
  std::vector<I> x(n + 1);
  for (int i = 0; i < n; ++i) {
    I t = cost.data()[i];
    insist(t > 0 && t <= top - x[i]);
    x[i + 1] = x[i] + t;
  }
  Z total = 0;
  std::vector<int> head(n + 1, -1), next(m);
  for (int j = 0; j < m; ++j) {
    const I *p = spans.data(j);
    I w = mass.data()[j];
    insist(w >= 0 && 0 <= p[0] && p[0] < p[1] && p[1] <= n);
    total += w;
    next[j] = head[p[1]];
    head[p[1]] = j;
  }
  insist(total * scale + scale <= (Z(1) << 62));
  std::vector<I> value((n + 1) * scale);
  std::vector<int> prev((n + 1) * scale, -1);
  std::vector<I> scan;
  if (direct)
    scan.resize(n);
  Active live(n + 1);
  I visits = 0, dropped = 0, states = 0, traversals = 0, diagonals = 0;
  int low = 0, high = 0;
  I u = -B;
  for (;;) {
    while (low <= n && x[low] < u)
      ++low;
    if (low > n)
      break;
    // Do not iterate over any missing source coordinates.
    u = std::max(u, x[low] - B);
    while (high < n && x[high + 1] <= u + B)
      ++high;
    insist(low <= high && x[low] >= u && x[high] <= u + B);
    ++diagonals;
    if (!direct)
      for (int r = low; r <= high; ++r)
        live.set[r] = {r, 1, r, r, 0};
    I maximum = 0;
    for (int r = low; r <= high; ++r) {
      states++;
      if (!r)
        continue;
      int b = int(x[r] - u), k = r * scale + b;
      value[k] = value[k - scale];
      if (r == low)
        continue;
      const int l = r - 1;
      int before = int(x[l] - u);
      I base = value[l * scale + before] + before;
      insist(base >= maximum);
      if (direct)
        scan[l] = base;
      else {
        live.set[l].step = base - maximum;
        if (l != low && base == maximum) {
          live.erase(l);
          ++dropped;
        }
        maximum = base;
      }
      for (int j = head[r]; j != -1; j = next[j]) {
        ++traversals;
        int a = int(spans.data(j)[0]);
        if (a < low)
          continue;
        I gain = mass.data()[j] * scale;
        if (!gain)
          continue;
        if (direct) {
          for (int t = low; t <= a; ++t)
            scan[t] += gain;
          visits += a - low + 1;
          continue;
        }
        while (true) {
          visits++;
          int t = live.after(a);
          if (t == r) {
            maximum += gain;
            break;
          }
          insist(t < r && live.set[t].step > 0);
          if (live.set[t].step > gain) {
            live.set[t].step -= gain;
            break;
          }
          gain -= live.set[t].step;
          live.erase(t);
          ++dropped;
        }
      }
      int best;
      if (direct) {
        best = int(std::max_element(scan.begin() + low, scan.begin() + r) -
                   scan.begin());
        visits += r - low;
        maximum = scan[best];
      } else
        best = live.last(r);
      insist(best >= low && best < r);
      if (maximum - b > value[k]) {
        value[k] = maximum - b;
        prev[k] = best;
      }
    }
    ++u;
  }
  insist(states == I(n + 1) * scale && traversals <= I(m) * scale);
  if (!direct)
    insist(visits <= traversals + dropped && dropped <= states);
  Bits out({q, n});
  Data gain(q), spent(q);
  for (int j = 0; j < q; ++j) {
    bool *take = out.mutable_data(j);
    if (n)
      std::fill(take, take + n, false);
    int left = int(cap(j)), r = n;
    while (r > 0) {
      int a = prev[r * scale + left];
      if (a < 0) {
        --r;
        continue;
      }
      insist(a < r && x[r] - x[a] <= left);
      std::fill(take + a, take + r, true);
      left -= int(x[r] - x[a]);
      r = a;
    }
    I paid = cap(j) - left;
    I adjusted = value[n * scale + int(cap(j))] + paid;
    insist(adjusted >= 0 && adjusted % scale == 0);
    gain.mutable_data()[j] = adjusted / scale;
    spent.mutable_data()[j] = paid;
  }
  return py::make_tuple(out, gain, spent, states, diagonals, traversals, visits,
                        dropped);
}
} // namespace
PYBIND11_MODULE(_bind_cap, m) {
  m.def("solve", &solve, py::arg("cost").noconvert(),
        py::arg("spans").noconvert(), py::arg("mass").noconvert(),
        py::arg("budgets").noconvert(), py::arg("direct") = false);
}
