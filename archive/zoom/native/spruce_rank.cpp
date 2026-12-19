// Stable rank fusion, exact lexical scoring and occurrence counts on sorted
// positions.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template <class T> using Buf = py::array_t<T, py::array::c_style>;
using D = Buf<double>;
using F = Buf<float>;
using I = Buf<int>;

void require(bool v) {
  if (!v)
    throw std::invalid_argument(
        "Check finite scores, sorted posting lists, weights and boundaries");
}

template <class T, class U> py::tuple rank(const Buf<T> &values) {
  static_assert(sizeof(T) == sizeof(U));
  require(values.ndim() == 2 && values.size() <= 100000000 &&
          values.shape(1) > 0);
  int m = int(values.shape(0)), n = int(values.shape(1));
  I order({m, n});
  D average({m, n});
  std::vector<U> keys(n);
  std::vector<int> temp(n);
  constexpr U sign = U(1) << (8 * sizeof(U) - 1);
  for (int i = 0; i < m; i++) {
    const auto x = values.data(i);
    int *idx = order.mutable_data(i);
    double *result = average.mutable_data(i);
    U delta = 0;
    for (int j = 0; j < n; j++) {
      T y = x[j];
      require(std::isfinite(y));
      U raw;
      std::memcpy(&raw, &y, sizeof(U));
      if (y == T(0))
        raw = 0; // Both signed zeros have exactly the same rank.
      keys[j] = (raw & sign) ? raw : ~(raw ^ sign);
      delta |= keys[0] ^ keys[j];
      idx[j] = j;
    }
    int *a = idx, *b = temp.data();
    for (int k = 0; k < int(8 * sizeof(U)); k += 8) {
      if (!((delta >> k) & 255))
        continue;
      std::array<int, 256> count{};
      for (int j = 0; j < n; j++)
        ++count[(keys[j] >> k) & 255];
      int u = 0;
      for (auto &total : count) {
        int v = total;
        total = u;
        u += v;
      }
      for (int j = 0; j < n; j++) {
        int id = a[j];
        b[count[(keys[id] >> k) & 255]++] = id;
      }
      std::swap(a, b);
    }
    if (a != idx)
      std::copy(a, a + n, idx);
    for (int j = 0; j < n;) {
      int k = j + 1;
      while (k < n && keys[idx[k]] == keys[idx[j]])
        ++k;
      double value = (j + k + 1) * 0.5;
      while (j < k)
        result[idx[j++]] = value;
    }
  }
  return py::make_tuple(average, order);
}

void score(const int *a, const int *b, int n, const double *penalty,
           const int *positions, int count, double *out,
           std::vector<int> &freq) {
  int lo = 0, hi = 0, total = 0;
  for (int i = 0; i < n; ++i) {
    while (lo < count && positions[lo] < a[i])
      ++lo;
    if (hi < lo)
      hi = lo;
    while (hi < count && positions[hi] < b[i])
      ++hi;
    freq[i] = hi - lo;
    total += hi > lo;
  }
  double w = std::log((n + 1.) / (total + 0.5));
  for (int i = 0; i < n; ++i)
    if (freq[i])
      out[i] += w * (2.2 * freq[i] / (freq[i] + penalty[i]));
}

void range_check(const int *a, const int *b, const D &penalty, int n,
                 int count) {
  require(penalty.ndim() == 1 && penalty.size() == n);
  for (int i = 0; i < n; i++)
    require(a[i] >= 0 && a[i] < b[i] && b[i] <= count &&
            (!i || (a[i - 1] <= a[i] && b[i - 1] <= b[i])) &&
            std::isfinite(penalty.data()[i]) && penalty.data()[i] > 0);
}

template <class T> Buf<T> array(const std::vector<T> &v) {
  Buf<T> out(v.size());
  std::copy(v.begin(), v.end(), out.mutable_data());
  return out;
}

py::tuple search(const I &ptr, const I &lo, const I &hi, const I &right,
                 const D &p, const D &h, const std::vector<I> &posts,
                 const I &active) {
  require(ptr.ndim() == 1 && ptr.size() >= 2 && ptr.size() < 10000000 &&
          ptr.data()[0] == 0 && lo.ndim() == 1 && hi.ndim() == 1 &&
          right.ndim() == 1 && lo.size() == hi.size() &&
          right.size() == lo.size() && lo.size() >= 1 && lo.size() < 10000000);
  int n = int(ptr.size() - 1), m = int(lo.size()), words = ptr.data()[n];
  require(words > 0 && right.data()[m - 1] == words && active.ndim() == 1 &&
          int(posts.size()) == active.size() && posts.size() < 100000);
  range_check(ptr.data(), ptr.data() + 1, p, n, words);
  range_check(lo.data(), hi.data(), h, m, words);
  for (int i = 0; i < m; i++)
    require(right.data()[i] > (i ? right.data()[i - 1] : 0));
  D a(n), b(m);
  std::fill_n(a.mutable_data(), n, 0.);
  std::fill_n(b.mutable_data(), m, 0.);
  std::vector<int> offsets{0}, hits, freq(std::max(n, m));
  std::vector<double> weights;
  for (std::size_t k = 0; k < posts.size(); k++) {
    auto &z = posts[k];
    require(z.ndim() == 1 && z.size() > 0 && z.size() <= 100000000);
    int size = int(z.size());
    const int *pos = z.data();
    for (int j = 0; j < size; ++j)
      require(pos[j] >= 0 && pos[j] < words &&
              (j == 0 || pos[j] >= pos[j - 1]));
    score(ptr.data(), ptr.data() + 1, n, p.data(), pos, size, a.mutable_data(),
          freq);
    score(lo.data(), hi.data(), m, h.data(), pos, size, b.mutable_data(), freq);
    if (!active.data()[k])
      continue;
    int i = 0, groups = 0, stop = -1;
    for (int j = 0; j < size; j++) {
      if (j && pos[j] == pos[j - 1])
        continue;
      hits.push_back(pos[j]);
      if (pos[j] >= stop) {
        while (right.data()[i] <= pos[j])
          ++i;
        stop = right.data()[i];
        groups++;
      }
    }
    require(hits.size() <= 100000000);
    offsets.push_back(int(hits.size()));
    weights.push_back(std::sqrt(std::log((m + 1.) / (groups + 0.5))));
  }
  return py::make_tuple(a, b, array(offsets), array(hits), array(weights));
}

// A group of spans from the same core usually has only a few distinct
// boundaries.
D clues(const I &starts, const I &places, const D &weight, const I &spans,
        const I &sizes) {
  require(starts.ndim() == 1 && places.ndim() == 1 && weight.ndim() == 1 &&
          spans.ndim() == 2 && spans.shape(1) == 2 && sizes.ndim() == 1);
  require(starts.size() == weight.size() + 1 && starts.data()[0] == 0 &&
          starts.data()[weight.size()] == places.size());
  require(places.size() <= 100000000 && weight.size() <= 100000 &&
          spans.shape(0) <= 100000000);
  int n = int(spans.shape(0)), m = int(weight.size());
  D out({n, 5});
  double *z = out.mutable_data();
  std::fill_n(z, n * 5, 0.);
  for (int k = 0; k < m; k++) {
    require(starts.data()[k] >= 0 && starts.data()[k] < starts.data()[k + 1] &&
            starts.data()[k + 1] <= places.size() &&
            std::isfinite(weight.data()[k]) && weight.data()[k] > 0);
    auto a = places.data() + starts.data()[k],
         b = places.data() + starts.data()[k + 1];
    require(std::is_sorted(a, b));
  }
  int base = 0;
  std::vector<int> cumulative;
  for (py::ssize_t t = 0; t < sizes.size(); t++) {
    int count = sizes.data()[t];
    require(count > 0 && count <= n - base);
    int first = spans.data(base)[0], last = spans.data(base)[1];
    auto v = spans.data(base);
    for (int j = 0; j < count; j++) {
      int a = v[2 * j], b = v[2 * j + 1];
      require(a >= 0 && b > a);
      first = std::min(first, a);
      last = std::max(last, b);
    }
    require(last - first <= 100000);
    cumulative.resize(last - first + 1);
    for (int k = 0; k < m; k++) {
      const auto a = places.data() + starts.data()[k],
                 b = places.data() + starts.data()[k + 1];
      auto p = std::lower_bound(a, b, first);
      if (p == b || *p >= last)
        continue;
      std::fill(cumulative.begin(), cumulative.end(), 0);
      for (; p < b && *p < last; p++)
        ++cumulative[1 + *p - first];
      std::partial_sum(cumulative.begin(), cumulative.end(),
                       cumulative.begin());
      double w = weight.data()[k];
      for (int j = 0; j < count; j++) {
        int hits =
            cumulative[v[2 * j + 1] - first] - cumulative[v[2 * j] - first];
        if (!hits)
          continue;
        double *q = z + (base + j) * 5;
        q[0] += hits;
        q[1] += 1.;
        q[2] += w;
        q[3] += w * hits;
        q[4] = std::max(q[4], w);
      }
    }
    base += count;
  }
  require(base == n);
  return out;
}
} // namespace
PYBIND11_MODULE(_spruce_rank, m) {
  m.def("rank32", &rank<float, std::uint32_t>);
  m.def("rank64", &rank<double, std::uint64_t>);
  m.def("search", &search);
  m.def("clues", &clues);
}
