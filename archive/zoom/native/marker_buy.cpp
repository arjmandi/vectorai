// Pay once per specialist window. A marker is released only when all covering
// windows are present.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template <class T> using Vec = py::array_t<T, py::array::c_style>;
using Word = std::uint16_t;
struct Origin {
  Word stop;
  Word cap;
};

py::tuple buy(int n, int k, Vec<int> lower, Vec<int> upper, Vec<double> gain) {
  if (n < 0 || k < 0 || k > n || lower.ndim() != 1 || upper.ndim() != 1 ||
      gain.ndim() != 1 || lower.size() != upper.size() ||
      lower.size() != gain.size() || n > 5000000)
    throw std::invalid_argument("Check specialist budget");
  auto L = lower.unchecked<1>();
  auto R = upper.unchecked<1>();
  auto W = gain.unchecked<1>();
  int maxrun = 1;
  for (py::ssize_t a = 0; a < gain.size(); ++a) {
    if (L(a) < 0 || R(a) <= L(a) || R(a) > n || !std::isfinite(W(a)) ||
        std::abs(W(a)) > 1.e100)
      throw std::invalid_argument("Check marker bounds");
    if (R(a) - L(a) <= k)
      maxrun = std::max(maxrun, R(a) - L(a));
  }
  const int d = maxrun + 1;
  const auto m = std::int64_t(n) * (k + 1);
  if (maxrun > 65534 || m > 50000000 || std::int64_t(n) * d > 10000000 ||
      m * d > 300000000)
    throw std::invalid_argument(
        "Purchase table exceeds the implementation limit");
  Vec<bool> out(n);
  auto active = out.mutable_unchecked<1>();
  double best = 0;
  int allocated = 0;
  {
    py::gil_scoped_release release;
    std::vector<double> fees(n * d, 0.);
    for (py::ssize_t a = 0; a < gain.size(); ++a)
      if (R(a) - L(a) <= k)
        fees[(R(a) - 1) * d + R(a) - L(a)] += W(a);
    for (int i = 0; i < n; ++i)
      for (int r = 1; r < d; ++r)
        fees[i * d + r] += fees[i * d + r - 1];
    const double low = -std::numeric_limits<double>::infinity();
    std::vector<Origin> path(m);
    std::vector<double> memo((k + 1) * d, low), next((k + 1) * d, low);
    memo[0] = 0.;
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j <= std::min(i + 1, k); ++j) {
        Origin &from = path[i * (k + 1) + j];
        const double *same = memo.data() + j * d;
        double *target = next.data() + j * d;
        const auto winner = std::max_element(same, same + d);
        from.stop = Word(winner - same);
        target[0] = *winner;
        if (j == 0)
          continue;
        const double *prev = same - d;
        for (int r = 1; r < maxrun; ++r)
          target[r] = prev[r - 1] + fees[i * d + r];
        from.cap = Word(prev[maxrun - 1] >= prev[maxrun] ? maxrun - 1 : maxrun);
        target[maxrun] = prev[from.cap] + fees[i * d + maxrun];
      }
      memo.swap(next);
    }
    auto p = std::max_element(memo.begin(), memo.end());
    best = *p;
    int budget = int(p - memo.begin()) / d;
    allocated = budget;
    int r = int(p - memo.begin()) % d;
    for (int i = n - 1; i >= 0; --i) {
      const Origin &from = path[i * (k + 1) + budget];
      active(i) = r != 0;
      if (r > 0) {
        --budget;
        r = r == maxrun ? int(from.cap) : r - 1;
      } else
        r = int(from.stop);
    }
    if (budget != 0 || r != 0)
      throw std::runtime_error("Invalid purchase trace");
  }
  return py::make_tuple(out, best, allocated, maxrun);
}
} // namespace
PYBIND11_MODULE(_marker_buy, m) { m.def("buy", &buy); }
