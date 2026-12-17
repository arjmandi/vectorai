// Nearest occurrence in either direction. A sample at every posting and at
// both ends of a part is enough to maximize a sum of log-convex terms there.
#include <algorithm>
#include <array>
#include <cmath>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <vector>
namespace py = pybind11;
namespace {
template <class T> using Buf = py::array_t<T, py::array::c_style>;
using D = Buf<double>;
using I = Buf<int>;

void check(bool v) {
  if (!v)
    throw std::invalid_argument(
        "Check posting offsets, sorting, weights and boundaries");
}

struct Term {
  int start, end, curr;
  double mass;
};

py::tuple peaks(const I &right, const I &ptr, const I &loc, const D &weights,
                int stride) {
  check(right.ndim() == 1 && ptr.ndim() == 1 && loc.ndim() == 1 &&
        weights.ndim() == 1);
  check(right.size() > 0 && right.size() <= 10000000 &&
        ptr.size() == weights.size() + 1 && weights.size() <= 100000 &&
        loc.size() <= 100000000 && stride >= 0 && stride <= 100000000);
  int parts = int(right.size()), k = int(weights.size());
  const int *R = right.data(), *P = ptr.data(), *L = loc.data();
  int n = R[parts - 1];
  check(P[0] == 0 && P[k] == loc.size() && n > 0 && n <= 100000000);
  for (int j = 0; j < parts; j++)
    check(R[j] > (j ? R[j - 1] : 0));
  std::vector<Term> rows;
  rows.reserve(k);
  for (int i = 0; i < k; i++) {
    check(P[i + 1] > P[i] && P[i + 1] <= loc.size());
    for (int p = P[i]; p < P[i + 1]; p++)
      check(L[p] >= 0 && L[p] < n && (p == P[i] || L[p] > L[p - 1]));
    double w = weights.data()[i];
    check(std::isfinite(w) && w > 0 && w <= 10000);
    rows.push_back({P[i], P[i + 1], P[i], w});
  }

  D values({2, parts});
  I where({2, parts});
  int count = 0;
  for (int j = 0, left = 0; j < parts; left = R[j++]) {
    int last = R[j] - 1;
    double best = -1, bare = -1;
    int spot = left, alone = left;
    int x = left;
    for (;;) {
      double total = 0, pairs = 0;
      int next = last;
      for (auto &t : rows) {
        while (t.curr < t.end && L[t.curr] <= x)
          ++t.curr;
        int dist = t.curr > t.start ? x - L[t.curr - 1] : n;
        if (t.curr < t.end) {
          dist = std::min(dist, L[t.curr] - x);
          next = std::min(next, L[t.curr]);
        }
        double a = 18.0 / (18 + dist), b = 72.0 / (72 + dist);
        double e = t.mass * (0.35 * a * a + 0.65 * b * b);
        pairs += total * e;
        total += e;
      }
      if (total > bare) {
        bare = total;
        alone = x;
      }
      if (total + pairs > best) {
        best = total + pairs;
        spot = x;
      }
      ++count;
      if (x == last)
        break;
      x = stride ? std::min(x + stride, last) : next;
    }
    values.mutable_data(0)[j] = best;
    values.mutable_data(1)[j] = bare;
    where.mutable_data(0)[j] = spot;
    where.mutable_data(1)[j] = alone;
  }
  return py::make_tuple(values, where, count);
}
} // namespace
PYBIND11_MODULE(_guten, m) { m.def("peaks", &peaks); }
