// Progressive containment of an uncertain support interval. Every rise
// enters through a right endpoint and every fall leaves through a left one.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <tuple>
#include <vector>
namespace py = pybind11;
namespace {
using Mass = std::int64_t;
template <class T> using Buf = py::array_t<T, py::array::c_style>;
using D = Buf<Mass>;
using I = Buf<int>;

void check(bool v) {
  if (!v)
    throw std::invalid_argument("Check phrases, lengths, grid and mass");
}

struct Atom {
  int a, b;
  Mass weight;
};
struct Change {
  int x;
  Mass d;
};
struct Level {
  int width;
  int end;
  std::vector<int> pos;
  std::vector<Mass> raw, value;
  Level(int w, int n) : width(w), end(n - w) {}
  void integrate() { std::partial_sum(raw.begin(), raw.end(), raw.begin()); }
  void dense(const std::vector<Atom> &atoms) {
    pos.resize(end + 1);
    std::iota(pos.begin(), pos.end(), 0);
    raw.assign(end + 1, 0);
    for (auto t : atoms)
      if (t.b - t.a <= width) {
        raw[std::max(0, t.b - width)] += t.weight;
        if (t.a < end)
          raw[t.a + 1] -= t.weight;
      }
    integrate();
  }

  void sparse(const std::vector<Atom> &by_start,
              const std::vector<Atom> &by_end) {
    std::vector<Change> a, b;
    a.reserve(by_start.size() + 1);
    b.reserve(by_end.size());
    a.push_back({0, 0});
    for (auto t : by_start)
      if (t.b - t.a <= width && t.a < end)
        a.push_back({t.a + 1, -t.weight});
    for (auto t : by_end)
      if (t.b - t.a <= width)
        b.push_back({std::max(0, t.b - width), t.weight});
    pos.reserve(a.size() + b.size());
    raw.reserve(a.size() + b.size());
    std::size_t i = 0, j = 0;
    while (i < a.size() || j < b.size()) {
      int x = std::min(i == a.size() ? end + 1 : a[i].x,
                       j == b.size() ? end + 1 : b[j].x);
      Mass d = 0;
      while (i < a.size() && a[i].x == x)
        d += a[i++].d;
      while (j < b.size() && b[j].x == x)
        d += b[j++].d;
      // Keep zero net changes. The previous window maximum can jump.
      pos.push_back(x);
      raw.push_back(d);
    }
    integrate();
  }

  int run(int x) const {
    check(x >= 0 && x <= end);
    return int(std::upper_bound(pos.begin(), pos.end(), x) - pos.begin()) - 1;
  }
  void slide(const Level &p) {
    const int delta = width - p.width;
    const int n = int(p.pos.size());
    std::vector<int> queue(n);
    int a = 0, b = 0, j = 0;
    value = raw;
    for (std::size_t i = 0; i < pos.size(); i++) {
      const int x = pos[i];
      while (j < n && p.pos[j] <= x + delta) {
        while (a < b && p.value[queue[b - 1]] < p.value[j])
          --b;
        queue[b++] = j++;
      }
      while (a < b && queue[a] + 1 < n && p.pos[queue[a] + 1] <= x)
        ++a;
      check(a < b);
      value[i] += p.value[queue[a]];
    }
  }
  int pick(int left, int right, bool joint = false) const {
    check(0 <= left && left <= right && right <= end);
    const auto &amount = joint ? value : raw;
    int j = run(left);
    int best = j;
    for (int i = j + 1; i < int(pos.size()) && pos[i] <= right; i++) {
      if (amount[i] > amount[best])
        best = i;
    }
    return std::max(left, pos[best]);
  }
};

py::tuple solve(const I &spans, const D &weight, const I &width, int words,
                int step, bool sparse) {
  check(spans.ndim() == 2 && spans.shape(1) == 2 && spans.shape(0) <= 1000000 &&
        weight.ndim() == 1 && weight.size() == spans.shape(0));
  check(width.ndim() == 1 && width.size() >= 1 && width.size() <= 64 &&
        words > 0 && words <= 100000000 && step > 0 && step <= words);
  int m = int(spans.shape(0)), layers = int(width.size()), n = words / step;
  check(Mass(layers) * std::min(n, sparse ? 2 * m + 1 : n) <= 10000000);
  std::vector<Atom> atoms;
  atoms.reserve(m);
  Mass total = 0;
  for (int i = 0; i < m; i++) {
    int a = spans.data(i)[0], b = spans.data(i)[1];
    Mass v = weight.data()[i];
    check(0 <= a && a < b && b <= words && v >= 0 && v <= (Mass(1) << 52));
    total += v;
    check(total <= (Mass(1) << 52));
    int left = a / step, right = (b + step - 1) / step;
    if (right <= n)
      atoms.push_back({left, right, v});
  }
  std::vector<Atom> other;
  if (sparse) {
    other = atoms;
    std::sort(atoms.begin(), atoms.end(),
              [](auto p, auto q) { return p.a < q.a; });
    std::sort(other.begin(), other.end(),
              [](auto p, auto q) { return p.b < q.b; });
  }
  std::vector<Level> table;
  table.reserve(layers);
  I visits(layers);
  for (int i = 0; i < layers; i++) {
    int w = width.data()[i];
    check(w > 0 && w <= words && w % step == 0 &&
          (!i || w > width.data()[i - 1]));
    table.emplace_back(w / step, n);
    Level &t = table.back();
    if (sparse)
      t.sparse(atoms, other);
    else
      t.dense(atoms);
    visits.mutable_data()[i] = int(t.pos.size());
    if (i == 0)
      t.value = t.raw;
    else
      t.slide(table[i - 1]);
  }

  I chosen({4, layers});
  D rewards({4, layers});
  int *joint = chosen.mutable_data(0), *free = chosen.mutable_data(1);
  int *grow = chosen.mutable_data(2), *shrink = chosen.mutable_data(3);
  for (int i = layers - 1; i >= 0; i--) {
    const auto &t = table[i];
    free[i] = t.pick(0, t.end);
    if (i == layers - 1) {
      joint[i] = t.pick(0, t.end, true);
      shrink[i] = free[i];
    } else {
      int d = table[i + 1].width - t.width;
      joint[i] = t.pick(joint[i + 1], joint[i + 1] + d, true);
      shrink[i] = t.pick(shrink[i + 1], shrink[i + 1] + d);
    }
  }
  grow[0] = free[0];
  for (int i = 1; i < layers; i++) {
    const auto &t = table[i];
    int d = t.width - table[i - 1].width;
    grow[i] =
        t.pick(std::max(0, grow[i - 1] - d), std::min(grow[i - 1], t.end));
  }
  Mass best = table.back().value[table.back().run(joint[layers - 1])];
  for (int r = 0; r < 4; r++) {
    Mass sum = 0;
    for (int i = 0; i < layers; i++) {
      int &x = chosen.mutable_data(r)[i];
      Mass v = table[i].raw[table[i].run(x)];
      check(v >= 0 && v <= total);
      rewards.mutable_data(r)[i] = v;
      x *= step;
      sum += v;
    }
    check(r == 0 ? sum == best : (r == 1 ? sum >= best : sum <= best));
  }
  return py::make_tuple(chosen, rewards, visits);
}
} // namespace
PYBIND11_MODULE(_guten_windows, m) { m.def("solve", &solve); }
