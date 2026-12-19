// Progressive one/two/four-section displays from a strictly forward relevance
// path.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <tuple>
#include <vector>
namespace py = pybind11;
namespace {
using Mask = std::uint64_t;
template <class T> using Buf = py::array_t<T, py::array::c_style>;
using D = Buf<double>;
using I = Buf<int>;
using U = Buf<Mask>;
void check(bool ok) {
  if (!ok)
    throw std::invalid_argument("Check sizes, charges and path probabilities");
}
inline Mask bit(int i) { return Mask(1) << i; }
struct Value {
  double y = 0;
  int cost = 0;
  Mask key = 0;
  bool beats(const Value &r) const {
    if (y != r.y)
      return y > r.y;
    return std::tie(cost, key) < std::tie(r.cost, r.key);
  }
};
struct Choice {
  double y = 0;
  int cost = 0;
  std::array<Mask, 3> key{};
  std::array<double, 3> each{};
  bool beats(const Choice &r) const {
    if (y != r.y)
      return y > r.y;
    return std::tie(cost, key) < std::tie(r.cost, r.key);
  }
  Choice last(const Value &r) const {
    return Choice{y + r.y,
                  cost + r.cost,
                  {key[0], key[1], r.key},
                  {each[0], each[1], r.y}};
  }
};
inline Choice best(const Choice &x, const Choice &y) {
  return x.beats(y) ? x : y;
}
struct Search {
  int n;
  const double *a, *b, *e;
  const int *word, *cap;
  bool bounded;
  std::vector<int> order;
  std::vector<Choice> small;
  Choice answer{};
  std::array<Value, 3> alone{};
  std::array<int, 4> count{1, 1, 0, 0};
  std::array<int, 4> pick{};
  double upper = 0;
  double *q;

  Search(int size, const double *x, const int *w, const int *h, bool use,
         double *credits)
      : n(size), a(x), b(x + n), e(b + n * n), word(w), cap(h), bounded(use),
        small(n * n), q(credits) {
    double sum = 0;
    for (int i = 0; i < n; ++i) {
      check(std::isfinite(a[i]) && a[i] >= 0 && std::isfinite(e[i]) &&
            e[i] >= 0);
      sum += a[i];
      double row = e[i];
      for (int j = 0; j < n; ++j) {
        double v = b[n * i + j];
        check(std::isfinite(v) && v >= 0 && (i < j || v == 0));
        row += v;
      }
      check(std::abs(row - 1.) < 1.e-10);
      if (word[i] <= cap[2])
        order.push_back(i);
      q[i] = 0.;
    }
    check(std::abs(sum - 1.) < 1.e-10);
  }

  void shares() {
    std::vector<std::array<double, 4>> l(n), r(n);
    for (int i : order) {
      l[i][0] = a[i];
      r[i][0] = e[i];
    }
    for (int k = 1; k < 4; ++k)
      for (int i : order)
        for (int j : order)
          if (j > i) {
            l[j][k] += l[i][k - 1] * b[n * i + j];
            r[i][k] += b[n * i + j] * r[j][k - 1];
          }
    for (int i : order)
      for (int k = 0; k < 4; ++k)
        for (int j = 0; j < 4 - k; ++j)
          q[i] += l[i][k] * r[i][j] / double(k + j + 1);
    std::sort(order.begin(), order.end(),
              [&](int i, int j) { return q[i] != q[j] ? q[i] > q[j] : i < j; });
  }

  void finish(const Choice &earlier, const Value &last) {
    auto trial = earlier.last(last);
    if (trial.beats(answer))
      answer = trial;
    if (!bounded && last.beats(alone[2]))
      alone[2] = last;
  }

  void early() {
    std::vector<Value> one(n);
    for (int i : order) {
      ++count[0];
      ++count[1];
      Value last{a[i] * e[i], word[i], bit(i)};
      if (word[i] <= cap[0] && last.beats(one[i]))
        one[i] = last;
      if (one[i].beats(alone[0]))
        alone[0] = one[i];
      Choice v{};
      if (word[i] <= cap[1]) {
        auto first = one[i];
        v = best(v, Choice{first.y + last.y,
                           first.cost + last.cost,
                           {first.key, last.key, 0},
                           {first.y, last.y, 0}});
        if (last.beats(alone[1]))
          alone[1] = last;
      }
      upper = std::max(upper, v.y);
      small[n * i + i] = v;
      finish(v, last);
    }
    for (int i : order)
      for (int j : order)
        if (i < j) {
          int cost = word[i] + word[j];
          if (cost > cap[2])
            continue;
          ++count[0];
          ++count[1];
          double y = a[i] * e[i] + (a[j] + a[i] * b[n * i + j]) * e[j];
          Value last{y, cost, bit(i) | bit(j)};
          Choice v = best(small[n * i + i], small[n * j + j]);
          if (cost <= cap[1]) {
            auto first = one[i].beats(one[j]) ? one[i] : one[j];
            v = best(v, Choice{first.y + y,
                               first.cost + cost,
                               {first.key, last.key, 0},
                               {first.y, y, 0}});
            if (last.beats(alone[1]))
              alone[1] = last;
          }
          upper = std::max(upper, v.y);
          small[n * i + j] = small[n * j + i] = v;
          finish(v, last);
        }
  }

  // Compute in source order in both scans, irrespective of branch order.
  template <int length> inline double value() const {
    auto s = pick;
    for (int j = 1; j < length; ++j)
      for (int r = j; r > 0 && s[r] < s[r - 1]; --r)
        std::swap(s[r], s[r - 1]);
    double z[4] = {}, sum = 0;
    for (int j = 0; j < length; ++j) {
      int k = s[j];
      z[j] = a[k];
      for (int i = 0; i < j; ++i)
        z[j] += z[i] * b[n * s[i] + k];
      sum += z[j] * e[k];
    }
    return sum;
  }

  template <int depth, bool screen>
  void branch(int start, int cost, Mask key, double credit,
              const Choice &prev) {
    if constexpr (depth >= 3) {
      ++count[0];
      finish(prev, Value{value<depth>(), cost, key});
    }
    if constexpr (depth < 4) {
      int size = int(order.size());
      // The empty through two-section displays were included in early().
      if (depth + size - start < 3)
        return;
      for (int j = start; j < size; ++j) {
        if (depth + size - j < 3)
          break;
        int pos = order[j];
        if constexpr (screen) {
          ++count[2];
          double bound = upper + credit;
          for (int k = j; k < std::min(size, j + 4 - depth); ++k)
            bound += q[order[k]];
          if (bound + 1.e-11 < answer.y) {
            ++count[3];
            break;
          }
        }
        int price = cost + word[pos];
        if (price > cap[2])
          continue;
        pick[depth] = pos;
        Choice next = prev;
        if constexpr (depth == 0)
          next = small[n * pos + pos];
        for (int k = 0; k < depth; ++k)
          next = best(next, small[n * pick[k] + pos]);
        branch<depth + 1, screen>(j + 1, price, key | bit(pos),
                                  screen ? credit + q[pos] : 0, next);
      }
    }
  }

  void solve() {
    early();
    if (bounded) {
      shares();
      branch<0, true>(0, 0, 0, 0, Choice{});
    } else
      branch<0, false>(0, 0, 0, 0, Choice{});
  }
};

py::tuple solve(const D &paths, const I &words, const I &caps, bool screen) {
  check(paths.ndim() == 3 && paths.shape(0) > 0 && paths.shape(0) <= 100000 &&
        paths.shape(2) > 0 && paths.shape(2) <= 63 &&
        paths.shape(1) == paths.shape(2) + 2);
  int batch = int(paths.shape(0)), n = int(paths.shape(2));
  check(words.ndim() == 1 && words.size() == n && caps.ndim() == 1 &&
        caps.size() == 3);
  for (int j = 0; j < n; ++j)
    check(words.data()[j] > 0 && words.data()[j] <= 10000000);
  for (int j = 0; j < 3; ++j)
    check(caps.data()[j] >= 0 && caps.data()[j] <= 1000000000 &&
          (!j || caps.data()[j] >= caps.data()[j - 1]));
  U nested({batch, 3}), free({batch, 3});
  D score({batch, 3}), q({batch, n});
  I work({batch, 4});
  for (int j = 0; j < batch; ++j) {
    Search s(n, paths.data(j), words.data(), caps.data(), screen,
             q.mutable_data(j));
    s.solve();
    for (int k = 0; k < 3; ++k) {
      nested.mutable_data(j)[k] = s.answer.key[k];
      score.mutable_data(j)[k] = s.answer.each[k];
      free.mutable_data(j)[k] = screen ? 0 : s.alone[k].key;
    }
    std::copy_n(s.count.data(), 4, work.mutable_data(j));
  }
  return py::make_tuple(nested, score, work, free, q);
}
} // namespace
PYBIND11_MODULE(_fable, m) { m.def("solve", &solve); }
